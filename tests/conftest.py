"""Shared pytest fixtures.

The default pytest ``tmp_path`` root is a 0700 directory under the Windows
user's temp directory. In the confined workspace used for this project that
root can be unreadable, so tests use a small ignored directory inside ``.work``
created with ordinary inherited permissions instead.
"""

from __future__ import annotations

import re
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace_tmp(request: pytest.FixtureRequest) -> Iterator[Path]:
    """Yield an empty, writable directory under the ignored ``.work`` tree."""

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)[:80]
    path = REPO_ROOT / ".work" / "dataforge" / "test-tmp" / f"{safe_name}-{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
