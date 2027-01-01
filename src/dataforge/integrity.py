"""Small file, JSON, timer and path helpers shared by the command-line tools."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\|/)")


def sha256_file(path: str | Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of bytes."""

    return hashlib.sha256(data).hexdigest()


def file_record(path: str | Path) -> dict[str, Any]:
    """Return the size and SHA-256 digest of a file."""

    file_path = Path(path)
    return {"bytes": file_path.stat().st_size, "sha256": sha256_file(file_path)}


def load_json(path: str | Path) -> Any:
    """Load a UTF-8 JSON document."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> None:
    """Write deterministic, LF-terminated, readable UTF-8 JSON."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    file_path.write_text(text, encoding="utf-8", newline="\n")


def parse_timer(value: str) -> float:
    """Convert the official delu timer string ``H:MM:SS.ffffff`` to seconds."""

    if not isinstance(value, str):
        raise ValueError(f"timer must be a string, got {type(value).__name__}")
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError(f"invalid timer string: {value!r}")
    hours, minutes, seconds = parts
    result = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid timer value: {value!r}")
    return result


def iter_strings(value: Any) -> Iterator[str]:
    """Yield every string nested in a JSON-like value."""

    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_strings(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from iter_strings(item)


def looks_absolute(value: str) -> bool:
    """Return True for drive-letter, UNC or POSIX-absolute path strings."""

    return bool(_ABSOLUTE_PATH.match(value))


def absolute_paths_in(value: Any) -> list[str]:
    """Return nested strings that look like machine-absolute paths."""

    return [text for text in iter_strings(value) if looks_absolute(text)]


def normalize_repo_path(value: str, repo_root: Path) -> str:
    """Rewrite a workspace path relative to ``repo_root`` using forward slashes.

    Relative inputs are normalized to POSIX form. An absolute path outside the
    repository is rejected so that machine-specific paths cannot leak into a
    repository artifact.
    """

    root = repo_root.resolve()
    path = Path(value)
    if path.is_absolute():
        resolved = path.resolve()
        try:
            return resolved.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError(f"path is outside the repository: {value!r}") from error
    return path.as_posix()


def is_finite_number(value: Any) -> bool:
    """Return True for a finite int/float that is not a bool."""

    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
