"""Unit tests for file, timer, JSON and path helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataforge.integrity import (
    absolute_paths_in,
    file_record,
    looks_absolute,
    normalize_repo_path,
    parse_timer,
    sha256_bytes,
    write_json,
)


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("0:00:05.303210", 5.30321),
        ("1:02:03.5", 3723.5),
        ("0:00:00.000000", 0.0),
    ],
)
def test_parse_timer_accepts_official_hms_format(text: str, seconds: float) -> None:
    assert parse_timer(text) == pytest.approx(seconds)


@pytest.mark.parametrize("bad", ["", "1:02", "a:00:01", "-1:00:00", "0:00:-1"])
def test_parse_timer_rejects_malformed_or_negative_values(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_timer(bad)


def test_write_json_is_deterministic_lf_and_round_trips(workspace_tmp: Path) -> None:
    target = workspace_tmp / "nested" / "value.json"
    value = {"b": 1, "a": [True, None, "中文"]}

    write_json(target, value)

    raw = target.read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r\n" not in raw
    assert json.loads(raw.decode("utf-8")) == value


def test_file_and_bytes_digests_agree(workspace_tmp: Path) -> None:
    target = workspace_tmp / "blob.bin"
    data = b"dataforge\x00evidence\n"
    target.write_bytes(data)

    record = file_record(target)

    assert record == {"bytes": len(data), "sha256": sha256_bytes(data)}


def test_absolute_path_detection_flags_machine_paths_only() -> None:
    windows = "C:\\work\\example\\data"
    posix = "/srv/example/data"
    unc = "\\\\server\\share\\file"
    value = {
        "windows": windows,
        "posix": posix,
        "unc": unc,
        "timer": "0:00:05.303210",
        "url": "https://example.org/data",
        "relative_windows": "exp\\dataforge-formal-v1\\mlp\\seed-0-evaluation\\0",
        "relative_posix": "results/formal/manifest.json",
    }

    assert absolute_paths_in(value) == [windows, posix, unc]
    assert not looks_absolute("bin\\model.py")
    assert not looks_absolute("0:00:05.303210")


def test_normalize_repo_path_returns_posix_relative_and_rejects_outside(
    workspace_tmp: Path,
) -> None:
    root = workspace_tmp / "repo"
    target = root / "results" / "formal" / "manifest.json"
    target.parent.mkdir(parents=True)
    target.write_text("{}", encoding="utf-8")

    assert normalize_repo_path(str(target), root) == "results/formal/manifest.json"
    assert normalize_repo_path("configs/../configs/mlp-seed-0.toml", root) == (
        "configs/../configs/mlp-seed-0.toml"
    )
    with pytest.raises(ValueError, match="outside the repository"):
        normalize_repo_path(str(workspace_tmp / "outside.txt"), root)
