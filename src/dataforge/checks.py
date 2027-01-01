"""A tiny ordered check collector shared by the verification commands."""

from __future__ import annotations

from typing import Any


class CheckLog:
    """Collect named boolean checks and a short reason for every failure."""

    def __init__(self) -> None:
        self.checks: dict[str, bool] = {}
        self.failures: dict[str, str] = {}

    def add(self, name: str, condition: Any, detail: str = "") -> bool:
        """Record one check and return its boolean result."""

        passed = bool(condition)
        self.checks[name] = passed
        if not passed:
            self.failures[name] = detail or "check failed"
        return passed

    @property
    def failed_names(self) -> list[str]:
        """Names of failed checks in insertion order."""

        return [name for name, passed in self.checks.items() if not passed]

    @property
    def total(self) -> int:
        """Number of recorded checks."""

        return len(self.checks)

    @property
    def all_passed(self) -> bool:
        """True when every recorded check passed."""

        return not self.failed_names
