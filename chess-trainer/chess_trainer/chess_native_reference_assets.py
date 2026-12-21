"""Verified acquisition for the isolated Searchless Chess reference experiment.

This module deliberately uses only the standard library and performs no work at
import time.  It is not a model loader and does not register assets globally.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from typing import Any, BinaryIO
import urllib.request
import zipfile


UPSTREAM_COMMIT = "90ae0e6b121673fc3079aaeffa047580bb600c0a"
DEFAULT_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "docs/research/chess_native_reference/upstream_manifest.json"
)
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "artifacts/chess_native_reference"
# These are hard ceilings, independent of an untrusted response's Content-Length.
# 270M's published archive is 2,011,006,753 bytes.  The unpacked ceiling leaves
# room for the known archive while making zip-bomb expansion impossible.
MAX_ARCHIVE_BYTES = 2_100_000_000
MAX_UNCOMPRESSED_BYTES = 2_200_000_000


class AssetIntegrityError(RuntimeError):
    """An acquired or local reference asset does not match its provenance."""


def _load_manifest(manifest: str | os.PathLike[str] | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(manifest, dict):
        data = manifest
    else:
        path = DEFAULT_MANIFEST if manifest is None else Path(manifest)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AssetIntegrityError(f"cannot read provenance manifest {path}: {exc}") from exc
    if data.get("schema_version") != 1 or data.get("upstream", {}).get("commit") != UPSTREAM_COMMIT:
        raise AssetIntegrityError("manifest schema or pinned upstream commit is not trusted")
    return data


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint(data: dict[str, Any], model: str) -> dict[str, Any]:
    try:
        record = data["checkpoints"][model]
    except KeyError as exc:
        raise AssetIntegrityError(f"unknown checkpoint label: {model!r}") from exc
    if model not in {"9M", "270M"}:
        raise AssetIntegrityError(f"checkpoint label is not enabled: {model!r}")
    archive = record.get("archive", {})
    if not isinstance(archive.get("generation"), (int, str)) or not isinstance(archive.get("size"), int):
        raise AssetIntegrityError(f"{model} archive lacks pinned generation or declared size")
    if archive["size"] <= 0 or archive["size"] > MAX_ARCHIVE_BYTES:
        raise AssetIntegrityError(f"{model} declared archive size exceeds safety ceiling")
    return record


def _reject_symlinks(path: Path, *, scan_tree: bool) -> None:
    """Reject symlinks in the input ancestry and, optionally, below it."""
    lexical = Path(os.path.abspath(os.fspath(path)))
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current /= part
        if current.is_symlink():
            raise AssetIntegrityError(f"symlink is forbidden in asset path: {current}")
    if scan_tree and lexical.is_dir():
        for member in lexical.rglob("*"):
            if member.is_symlink():
                raise AssetIntegrityError(f"symlink is forbidden in asset tree: {member}")


def _verify_files(root: Path, expected: dict[str, Any], *, exact: bool) -> None:
    if not root.is_dir():
        raise AssetIntegrityError(f"asset root is not a directory: {root}")
    expected_names = set(expected)
    if exact:
        actual_names = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        if actual_names != expected_names:
            missing = sorted(expected_names - actual_names)
            extra = sorted(actual_names - expected_names)
            raise AssetIntegrityError(f"asset member mismatch (missing={missing}, extra={extra})")
    for name, record in expected.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise AssetIntegrityError(f"missing or unsafe asset member: {name}")
        if "size" in record and path.stat().st_size != record["size"]:
            raise AssetIntegrityError(f"wrong size for asset member: {name}")
        if _sha256_file(path) != record["sha256"]:
            raise AssetIntegrityError(f"wrong sha256 for asset member: {name}")


def verify_upstream(
    source_dir: str | os.PathLike[str],
    manifest: str | os.PathLike[str] | dict[str, Any] | None = None,
) -> Path:
    """Fail closed unless all pinned source files match the upstream commit."""
    data = _load_manifest(manifest)
    source_path = Path(source_dir)
    _reject_symlinks(source_path, scan_tree=True)
    root = source_path.resolve()
    expected = data["upstream"]["files"]
    _verify_files(root, expected, exact=False)
    # Reject unpinned importable payloads anywhere in the checkout: callers put
    # this tree on sys.path, so root packages and native modules matter too.
    expected_python = {name for name in expected if name.endswith(".py")}
    importable_suffixes = {".py", ".pyc", ".pyo", ".so", ".pyd"}
    actual_importables = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in importable_suffixes
    }
    if actual_importables != expected_python:
        raise AssetIntegrityError(
            "upstream importable source set differs from the pinned manifest "
            f"(missing={sorted(expected_python - actual_importables)}, "
            f"extra={sorted(actual_importables - expected_python)})"
        )
    return root


def verify_checkpoint(
    checkpoint_root: str | os.PathLike[str],
    manifest: str | os.PathLike[str] | dict[str, Any] | None = None,
    *,
    model: str = "9M",
) -> Path:
    """Verify one fully trusted extracted checkpoint and return its step root."""
    data = _load_manifest(manifest)
    record = _checkpoint(data, model)
    expected = record.get("members")
    archive = record["archive"]
    if not archive.get("verified") or not isinstance(archive.get("sha256"), str) or not expected:
        raise AssetIntegrityError(f"{model} is not a trusted checkpoint manifest")
    checkpoint_path = Path(checkpoint_root)
    _reject_symlinks(checkpoint_path, scan_tree=True)
    root = checkpoint_path.resolve()
    suffix = Path(record["checkpoint_root"])
    candidates = (root / suffix, root / suffix.name, root)
    step = next((candidate for candidate in candidates if candidate.is_dir()), None)
    if step is None:
        raise AssetIntegrityError(f"{model} checkpoint step directory is absent")
    _verify_files(step, expected, exact=True)
    return step


def _safe_zip_name(info: zipfile.ZipInfo) -> PurePosixPath:
    name = PurePosixPath(info.filename)
    if name.is_absolute() or ".." in name.parts or "\\" in info.filename:
        raise AssetIntegrityError(f"unsafe archive member: {info.filename!r}")
    # Unix symlinks are unsafe even when their textual target looks local.
    if ((info.external_attr >> 16) & 0o170000) == 0o120000:
        raise AssetIntegrityError(f"archive symlink is forbidden: {info.filename!r}")
    return name


def _extract_verified(
    archive: Path, destination: Path, record: dict[str, Any], *, audit: bool = False
) -> dict[str, dict[str, Any]]:
    expected = record.get("members", {})
    prefix = PurePosixPath(record["checkpoint_root"])
    with zipfile.ZipFile(archive) as bundle:
        files: dict[str, zipfile.ZipInfo] = {}
        total = 0
        for info in bundle.infolist():
            name = _safe_zip_name(info)
            if info.is_dir():
                continue
            try:
                relative = name.relative_to(prefix)
            except ValueError as exc:
                raise AssetIntegrityError(f"unexpected archive member: {info.filename}") from exc
            key = relative.as_posix()
            if key in files or (not audit and key not in expected):
                raise AssetIntegrityError(f"duplicate or unexpected archive member: {info.filename}")
            if not audit and info.file_size != expected[key]["size"]:
                raise AssetIntegrityError(f"wrong uncompressed size: {info.filename}")
            total += info.file_size
            if total > MAX_UNCOMPRESSED_BYTES:
                raise AssetIntegrityError("checkpoint expands beyond the trusted size limit")
            files[key] = info
        if not audit and set(files) != set(expected):
            raise AssetIntegrityError("archive does not contain the complete checkpoint")
        members: dict[str, dict[str, Any]] = {}
        for key, info in files.items():
            output = destination / key
            output.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with bundle.open(info) as source, output.open("xb") as target:
                while block := source.read(1024 * 1024):
                    digest.update(block)
                    target.write(block)
            actual = digest.hexdigest()
            if not audit and actual != expected[key]["sha256"]:
                raise AssetIntegrityError(f"wrong extracted sha256: {info.filename}")
            members[key] = {"size": info.file_size, "sha256": actual}
    return members


def _download(
    url: str, output: Path, *, timeout: float, generation: str | None = None,
    max_bytes: int = MAX_ARCHIVE_BYTES,
) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "chess-trainer-provenance/1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, output.open("xb") as target:
            if generation is not None:
                observed = response.headers.get("x-goog-generation")
                if observed != generation:
                    raise AssetIntegrityError(
                        f"storage generation mismatch: expected {generation}, got {observed!r}"
                    )
            copied = 0
            while block := response.read(1024 * 1024):
                copied += len(block)
                if copied > max_bytes:
                    raise AssetIntegrityError("download exceeds the strict archive safety limit")
                target.write(block)
    except AssetIntegrityError:
        raise
    except Exception as exc:
        raise AssetIntegrityError(f"asset download failed: {exc}") from exc


def _stage_local_archive(source: str | os.PathLike[str], output: Path, *, max_bytes: int) -> None:
    """Copy a caller-supplied archive without following symlinks or over-reading it."""
    local = Path(source)
    _reject_symlinks(local, scan_tree=False)
    if not local.is_file() or local.is_symlink():
        raise AssetIntegrityError(f"local archive is not a regular non-symlink file: {local}")
    copied = 0
    try:
        with local.open("rb") as stream, output.open("xb") as target:
            while block := stream.read(1024 * 1024):
                copied += len(block)
                if copied > max_bytes:
                    raise AssetIntegrityError("local archive exceeds the strict declared-size limit")
                target.write(block)
    except AssetIntegrityError:
        raise
    except OSError as exc:
        raise AssetIntegrityError(f"cannot safely stage local archive: {exc}") from exc


def acquire_checkpoint(
    model: str,
    cache_dir: str | os.PathLike[str] = DEFAULT_CACHE,
    manifest: str | os.PathLike[str] | dict[str, Any] | None = None,
    *,
    timeout: float = 90.0,
    local_archive: str | os.PathLike[str] | None = None,
) -> Path:
    """Atomically acquire, archive-verify, extract, and member-verify a trusted model.

    ``local_archive`` permits a reviewed archive already present on disk to avoid
    another download. It is never read in place: the non-symlink regular file is
    staged under the exact declared-size limit before its archive hashes are used.
    """
    data = _load_manifest(manifest)
    record = _checkpoint(data, model)
    archive_record = record["archive"]
    if not archive_record.get("verified") or not archive_record.get("sha256") or not record.get("members"):
        raise AssetIntegrityError(
            f"{model} has no approved archive/member hashes; use audit_acquire_checkpoint first"
        )
    cache = Path(cache_dir).resolve()
    final = cache / model / Path(record["checkpoint_root"]).name
    if final.exists():
        return verify_checkpoint(final, data, model=model)
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{model}-acquire-", dir=cache))
    try:
        archive = work / f"{model}.zip"
        if local_archive is None:
            generation = str(archive_record["generation"])
            url = f'{archive_record["url"]}?generation={generation}'
            _download(
                url, archive, timeout=timeout, generation=generation,
                max_bytes=archive_record["size"],
            )
        else:
            _stage_local_archive(local_archive, archive, max_bytes=archive_record["size"])
        if (
            archive.stat().st_size != archive_record["size"]
            or _sha256_file(archive) != archive_record["sha256"]
            or (
                archive_record.get("md5") is not None
                and _md5_file(archive) != archive_record["md5"]
            )
        ):
            raise AssetIntegrityError(f"{model} archive size or integrity hashes do not match the manifest")
        staged = work / "checkpoint"
        staged.mkdir()
        _extract_verified(archive, staged, record)
        verify_checkpoint(staged, data, model=model)
        final.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(staged, final)
        except OSError:
            if final.exists():
                verify_checkpoint(final, data, model=model)
            else:
                raise
        return verify_checkpoint(final, data, model=model)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def acquire_9m(*args, **kwargs) -> Path:
    """Compatibility spelling for the already approved trusted 9M path."""
    return acquire_checkpoint("9M", *args, **kwargs)


def audit_acquire_checkpoint(
    model: str,
    candidate_manifest_output: str | os.PathLike[str],
    cache_dir: str | os.PathLike[str] = DEFAULT_CACHE,
    manifest: str | os.PathLike[str] | dict[str, Any] | None = None,
    *,
    timeout: float = 90.0,
    local_archive: str | os.PathLike[str] | None = None,
) -> Path:
    """Acquire a published-MD5 archive once and write, never trust, a candidate pin.

    This deliberately leaves no extracted checkpoint behind and never changes the
    trusted manifest. ``local_archive`` is for an archive already acquired under
    separately recorded generation controls; it is copied under the same exact
    declared-size ceiling and makes no network/header claim here. A reviewer must
    merge the emitted SHA/member inventory before ``acquire_checkpoint`` or the
    native loader will accept this model.
    """
    data = _load_manifest(manifest)
    record = _checkpoint(data, model)
    archive_record = record["archive"]
    if archive_record.get("verified") or archive_record.get("sha256") or record.get("members"):
        raise AssetIntegrityError(f"{model} is already trusted; audit acquisition is refused")
    if not archive_record.get("md5") or not record.get("checkpoint_root"):
        raise AssetIntegrityError(f"{model} audit requires published MD5 and checkpoint root")
    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{model}-audit-", dir=cache))
    try:
        archive = work / f"{model}.zip"
        if local_archive is None:
            generation = str(archive_record["generation"])
            _download(
                f'{archive_record["url"]}?generation={generation}', archive, timeout=timeout,
                generation=generation, max_bytes=archive_record["size"],
            )
            audit_mode = "generation_declared_size_published_md5"
        else:
            _stage_local_archive(local_archive, archive, max_bytes=archive_record["size"])
            audit_mode = "local_archive_after_generation_bound_download + published_md5"
        if archive.stat().st_size != archive_record["size"] or _md5_file(archive) != archive_record["md5"]:
            raise AssetIntegrityError(f"{model} archive size or published MD5 does not match")
        staged = work / "checkpoint"
        staged.mkdir()
        members = _extract_verified(archive, staged, record, audit=True)
        candidate = json.loads(json.dumps(data))
        candidate_record = candidate["checkpoints"][model]
        candidate_record["archive"]["sha256"] = _sha256_file(archive)
        candidate_record["archive"]["verified"] = False
        candidate_record["members"] = members
        candidate_record["audit"] = {
            "mode": audit_mode,
            "trusted": False,
            "review_required": True,
        }
        output = Path(candidate_manifest_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(f".{output.name}.tmp")
        temporary.write_text(json.dumps(candidate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, output)
        return output
    finally:
        shutil.rmtree(work, ignore_errors=True)


def materialize_upstream(
    destination: str | os.PathLike[str],
    manifest: str | os.PathLike[str] | dict[str, Any] | None = None,
    *,
    timeout: float = 90.0,
) -> Path:
    """Atomically materialize the hash-pinned source subset from GitHub."""
    data = _load_manifest(manifest)
    final = Path(destination).resolve()
    if final.exists():
        return verify_upstream(final, data)
    final.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".source-acquire-", dir=final.parent))
    try:
        archive = work / "source.zip"
        _download(data["upstream"]["archive_url"], archive, timeout=timeout)
        staged = work / "source"
        staged.mkdir()
        expected = data["upstream"]["files"]
        with zipfile.ZipFile(archive) as bundle:
            seen: set[str] = set()
            for info in bundle.infolist():
                name = _safe_zip_name(info)
                if info.is_dir() or len(name.parts) < 2:
                    continue
                relative = PurePosixPath(*name.parts[1:]).as_posix()
                if relative not in expected:
                    continue
                if relative in seen or info.file_size > 2_000_000:
                    raise AssetIntegrityError(f"unsafe source archive member: {relative}")
                seen.add(relative)
                output = staged / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(info) as source, output.open("xb") as target:
                    shutil.copyfileobj(source, target)
            if seen != set(expected):
                raise AssetIntegrityError("source archive lacks pinned files")
        verify_upstream(staged, data)
        os.replace(staged, final)
        return verify_upstream(final, data)
    finally:
        shutil.rmtree(work, ignore_errors=True)