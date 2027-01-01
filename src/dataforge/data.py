"""Prepare the single approved Wine dataset from the official ``data.tar``."""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path
from typing import Any

from . import constants as c
from .integrity import sha256_file


class DataPreparationError(RuntimeError):
    """Raised when the archive or the prepared dataset fails validation."""


def verify_dataset_dir(dataset_dir: Path, expected_files: dict[str, dict[str, Any]]) -> list[str]:
    """Return a list of missing, modified or unexpected files in a dataset dir."""

    problems: list[str] = []
    if not dataset_dir.is_dir():
        return [f"missing directory: {dataset_dir.name}"]
    present = {path.name for path in dataset_dir.iterdir() if path.is_file()}
    for name, spec in expected_files.items():
        path = dataset_dir / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        if path.stat().st_size != spec["bytes"]:
            problems.append(f"size mismatch: {name}")
        elif sha256_file(path) != spec["sha256"]:
            problems.append(f"sha256 mismatch: {name}")
    for extra in sorted(present - set(expected_files)):
        problems.append(f"unexpected file: {extra}")
    for extra_dir in sorted(path.name for path in dataset_dir.iterdir() if path.is_dir()):
        problems.append(f"unexpected directory: {extra_dir}")
    return problems


def extract_selected_dataset(
    archive_path: Path,
    data_root: Path,
    dataset_name: str,
    expected_files: dict[str, dict[str, Any]],
) -> list[str]:
    """Extract only the selected top-level dataset directory into a staging dir.

    Members outside ``dataset_name/`` are ignored. Nested paths, links and
    unexpected files inside the selected directory are rejected. The staging
    directory is renamed to the final name only after every expected file has
    matched its frozen size and SHA-256.
    """

    target = data_root / dataset_name
    staging = data_root / f"{dataset_name}.partial"
    if target.exists():
        raise DataPreparationError(f"target already exists: {target.name}")
    if staging.exists():
        raise DataPreparationError(f"staging directory already exists: {staging.name}")
    data_root.mkdir(parents=True, exist_ok=True)
    staging.mkdir()
    extracted: set[str] = set()
    prefix = f"{dataset_name}/"
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            for member in archive:
                name = member.name
                if name.startswith("./"):
                    name = name[2:]
                if not name.startswith(prefix):
                    continue
                relative = name[len(prefix) :]
                if relative == "" and member.isdir():
                    continue
                if not relative or "/" in relative or "\\" in relative or relative in {".", ".."}:
                    raise DataPreparationError(f"unsafe or nested member: {member.name!r}")
                if member.isdir():
                    continue
                if not member.isreg():
                    raise DataPreparationError(f"non-regular member: {member.name!r}")
                if relative not in expected_files:
                    raise DataPreparationError(f"unexpected member: {relative}")
                if relative in extracted:
                    raise DataPreparationError(f"duplicate member: {relative}")
                source = archive.extractfile(member)
                if source is None:
                    raise DataPreparationError(f"cannot read member: {relative}")
                data = source.read()
                spec = expected_files[relative]
                if len(data) != spec["bytes"] or _sha256(data) != spec["sha256"]:
                    raise DataPreparationError(f"member failed frozen hash: {relative}")
                (staging / relative).write_bytes(data)
                extracted.add(relative)
        missing = sorted(set(expected_files) - extracted)
        if missing:
            raise DataPreparationError(f"missing members: {', '.join(missing)}")
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return sorted(extracted)


def _sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def prepare_dataset(archive_path: str | Path, root: Path = c.REPO_ROOT) -> dict[str, Any]:
    """Verify ``data.tar`` and prepare only ``classif-num-medium-0-wine``.

    An existing dataset directory is accepted only if all eight files match the
    frozen manifest; it is never overwritten.
    """

    archive = Path(archive_path).resolve()
    if not archive.is_file():
        raise DataPreparationError(f"archive not found: {archive}")
    archive_sha256 = sha256_file(archive)
    if archive_sha256 != c.DATA_ARCHIVE_SHA256:
        raise DataPreparationError(
            f"data.tar SHA-256 mismatch: expected {c.DATA_ARCHIVE_SHA256}, got {archive_sha256}"
        )
    data_root = root / c.PAPER_DIR / "data"
    target = data_root / c.DATASET_NAME
    if target.exists():
        problems = verify_dataset_dir(target, c.DATASET_FILES)
        if problems:
            raise DataPreparationError(
                "existing dataset directory does not match the frozen manifest "
                f"and will not be overwritten: {'; '.join(problems)}"
            )
        status = "already_prepared"
        files = sorted(c.DATASET_FILES)
    else:
        files = extract_selected_dataset(archive, data_root, c.DATASET_NAME, c.DATASET_FILES)
        problems = verify_dataset_dir(target, c.DATASET_FILES)
        if problems:
            raise DataPreparationError("; ".join(problems))
        status = "extracted"
    return {
        "status": status,
        "archive_sha256": archive_sha256,
        "dataset": c.DATASET_NAME,
        "target": target,
        "files": files,
    }
