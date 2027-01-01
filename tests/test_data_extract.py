"""Unit tests for the selective Wine extraction helper using synthetic archives."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from dataforge.data import (
    DataPreparationError,
    extract_selected_dataset,
    prepare_dataset,
    verify_dataset_dir,
)


def _spec(data: bytes) -> dict[str, object]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _make_tar(path: Path, members: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w") as archive:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


def test_extracts_only_the_selected_dataset_and_verifies_hashes(
    workspace_tmp: Path,
) -> None:
    archive = _make_tar(
        workspace_tmp / "data.tar",
        {
            "other/READY": b"",
            "other/secret.txt": b"must not be extracted",
            "toy/READY": b"",
            "toy/hello.txt": b"hello",
        },
    )
    expected = {"READY": _spec(b""), "hello.txt": _spec(b"hello")}
    data_root = workspace_tmp / "data"

    extracted = extract_selected_dataset(archive, data_root, "toy", expected)

    target = data_root / "toy"
    assert extracted == ["READY", "hello.txt"]
    assert (target / "hello.txt").read_bytes() == b"hello"
    assert not (target / "secret.txt").exists()
    assert not (data_root / "other").exists()
    assert not (data_root / "toy.partial").exists()
    assert verify_dataset_dir(target, expected) == []


def test_rejects_an_unexpected_member_and_cleans_staging(workspace_tmp: Path) -> None:
    archive = _make_tar(
        workspace_tmp / "data.tar",
        {"toy/hello.txt": b"hello", "toy/extra.txt": b"unexpected"},
    )
    expected = {"hello.txt": _spec(b"hello")}
    data_root = workspace_tmp / "data"

    with pytest.raises(DataPreparationError, match="unexpected member"):
        extract_selected_dataset(archive, data_root, "toy", expected)

    assert not (data_root / "toy").exists()
    assert not (data_root / "toy.partial").exists()


def test_rejects_nested_members_inside_the_dataset(workspace_tmp: Path) -> None:
    archive = _make_tar(workspace_tmp / "data.tar", {"toy/sub/nested.txt": b"nested"})
    expected = {"sub/nested.txt": _spec(b"nested")}
    data_root = workspace_tmp / "data"

    with pytest.raises(DataPreparationError, match="unsafe or nested"):
        extract_selected_dataset(archive, data_root, "toy", expected)

    assert not (data_root / "toy").exists()
    assert not (data_root / "toy.partial").exists()


def test_rejects_a_member_with_wrong_hash(workspace_tmp: Path) -> None:
    archive = _make_tar(workspace_tmp / "data.tar", {"toy/hello.txt": b"tampered"})
    expected = {"hello.txt": _spec(b"hello")}
    data_root = workspace_tmp / "data"

    with pytest.raises(DataPreparationError, match="failed frozen hash"):
        extract_selected_dataset(archive, data_root, "toy", expected)

    assert not (data_root / "toy").exists()
    assert not (data_root / "toy.partial").exists()


def test_refuses_to_overwrite_an_existing_target(workspace_tmp: Path) -> None:
    archive = _make_tar(workspace_tmp / "data.tar", {"toy/hello.txt": b"hello"})
    expected = {"hello.txt": _spec(b"hello")}
    data_root = workspace_tmp / "data"
    extract_selected_dataset(archive, data_root, "toy", expected)

    with pytest.raises(DataPreparationError, match="already exists"):
        extract_selected_dataset(archive, data_root, "toy", expected)


def test_prepare_dataset_rejects_an_archive_with_the_wrong_digest(
    workspace_tmp: Path,
) -> None:
    fake = workspace_tmp / "data.tar"
    fake.write_bytes(b"not the official archive")

    with pytest.raises(DataPreparationError, match="SHA-256 mismatch"):
        prepare_dataset(fake, root=workspace_tmp)

    assert not (workspace_tmp / "third_party").exists()
