"""Read-only checks of frozen inputs: upstream code, configs and the env lock."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from . import constants as c
from .checks import CheckLog
from .integrity import file_record, load_json, sha256_bytes, sha256_file


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def _read_json(path: Path) -> Any | None:
    try:
        return load_json(path)
    except (OSError, ValueError):
        return None


def lock_digests(path: Path) -> dict[str, Any]:
    """Return raw and LF-normalized digests plus the line count of a lock file."""

    data = path.read_bytes()
    lines = len(data.decode("utf-8").splitlines())
    return {
        "bytes": len(data),
        "sha256_raw": sha256_bytes(data),
        "sha256_lf": sha256_bytes(data.replace(b"\r\n", b"\n")),
        "lines": lines,
    }


def check_provenance(root: Path = c.REPO_ROOT) -> dict[str, Any]:
    """Check the repository's frozen upstream subset, configs and lock file."""

    log = CheckLog()
    repo = root.resolve()

    # --- upstream subset -------------------------------------------------
    upstream_dir = repo / c.THIRD_PARTY_DIR
    upstream = _read_json(upstream_dir / "PROVENANCE.json")
    if not isinstance(upstream, dict):
        log.add("upstream.provenance_readable", False, "PROVENANCE.json missing or invalid")
        upstream = {}
    else:
        log.add("upstream.provenance_readable", True)
    meta = upstream.get("upstream", {}) if isinstance(upstream, dict) else {}
    log.add(
        "upstream.provenance_identity",
        upstream.get("kind") == "dataforge.upstream-subset-provenance"
        and meta.get("repository") == c.UPSTREAM_REPOSITORY
        and meta.get("commit") == c.UPSTREAM_COMMIT
        and meta.get("license") == c.UPSTREAM_LICENSE
        and meta.get("archive_sha256") == c.UPSTREAM_ARCHIVE_SHA256
        and meta.get("archive_bytes") == c.UPSTREAM_ARCHIVE_BYTES,
        "provenance identity does not match the frozen upstream constants",
    )
    upstream_files = upstream.get("files", {}) if isinstance(upstream, dict) else {}
    log.add(
        "upstream.file_set_exact",
        set(upstream_files) == set(c.UPSTREAM_FILE_SHA256),
        f"provenance lists {sorted(upstream_files)}",
    )
    for relative, expected in c.UPSTREAM_FILE_SHA256.items():
        path = upstream_dir / relative
        detail = ""
        try:
            record = file_record(path)
        except OSError:
            ok = False
            detail = f"missing: {relative}"
        else:
            ok = record["sha256"] == expected and (
                not isinstance(upstream_files.get(relative), dict)
                or (
                    upstream_files[relative].get("sha256") == expected
                    and upstream_files[relative].get("bytes") == record["bytes"]
                )
            )
            detail = f"{relative}: {record['sha256']} != {expected}"
        log.add(f"upstream.file[{relative}]", ok, detail)
    license_bytes = _read_bytes(upstream_dir / "LICENSE") or b""
    log.add(
        "upstream.license_is_apache_2",
        b"Apache License" in license_bytes and b"Version 2.0" in license_bytes,
        "the upstream LICENSE text is missing or not Apache-2.0",
    )
    log.add(
        "upstream.selection_has_no_unexpected_python",
        set(upstream.get("unexpected_python_files", [])) == set(),
        "unexpected Python files recorded in the subset",
    )

    # --- official configs and the non-formal smoke config ----------------
    configs_dir = repo / "configs"
    configs = _read_json(configs_dir / "PROVENANCE.json")
    if not isinstance(configs, dict):
        log.add("configs.provenance_readable", False, "configs/PROVENANCE.json missing")
        configs = {}
    else:
        log.add("configs.provenance_readable", True)
    config_meta = configs.get("upstream", {}) if isinstance(configs, dict) else {}
    log.add(
        "configs.provenance_identity",
        configs.get("kind") == "dataforge.config-provenance"
        and config_meta.get("repository") == c.UPSTREAM_REPOSITORY
        and config_meta.get("commit") == c.UPSTREAM_COMMIT,
        "config provenance identity does not match upstream constants",
    )
    formal = configs.get("formal", {}) if isinstance(configs, dict) else {}
    log.add(
        "configs.formal_set_exact",
        set(formal) == set(c.RUN_KEYS),
        f"formal configs listed: {sorted(formal)}",
    )
    for key in c.RUN_KEYS:
        expected = c.FORMAL_CONFIG_SHA256[key]
        path = configs_dir / f"{key}.toml"
        entry = formal.get(key, {}) if isinstance(formal, dict) else {}
        try:
            record = file_record(path)
        except OSError:
            ok = False
            detail = f"missing: configs/{key}.toml"
        else:
            ok = (
                record["sha256"] == expected
                and entry.get("sha256") == expected
                and entry.get("bytes") == record["bytes"]
                and entry.get("path") == f"configs/{key}.toml"
                and entry.get("upstream_path") == c.FORMAL_CONFIG_UPSTREAM_PATH[key]
            )
            detail = f"configs/{key}.toml does not match its frozen digest or provenance"
        log.add(f"configs.formal[{key}]", ok, detail)
    smoke_path = repo / c.NONFORMAL_SMOKE_CONFIG
    smoke_group = configs.get("nonformal_smoke", {}) if isinstance(configs, dict) else {}
    smoke_entry = (
        smoke_group.get(c.NONFORMAL_SMOKE_CONFIG_KEY, {}) if isinstance(smoke_group, dict) else {}
    )
    try:
        smoke_bytes = smoke_path.read_bytes()
        smoke_record = file_record(smoke_path)
    except OSError:
        smoke_bytes = b""
        smoke_record = {"bytes": -1, "sha256": ""}
    log.add(
        "configs.smoke_matches_provenance",
        smoke_record["sha256"] == c.NONFORMAL_SMOKE_SHA256
        and smoke_entry.get("sha256") == c.NONFORMAL_SMOKE_SHA256
        and smoke_entry.get("bytes") == smoke_record["bytes"]
        and smoke_entry.get("path") == c.NONFORMAL_SMOKE_CONFIG
        and smoke_entry.get("derived_from") == "configs/mlp-seed-0.toml",
        "the non-formal smoke config does not match its provenance",
    )
    try:
        official = tomllib.loads((configs_dir / "mlp-seed-0.toml").read_text(encoding="utf-8"))
        smoke = tomllib.loads(smoke_bytes.decode("utf-8"))
        only_smoke_override = smoke == {**official, "n_epochs": 1}
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        only_smoke_override = False
    log.add(
        "configs.smoke_only_changes_n_epochs",
        only_smoke_override and smoke_entry.get("n_epochs") == 1,
        "smoke config must equal configs/mlp-seed-0.toml except n_epochs = 1",
    )

    # --- frozen environment lock ----------------------------------------
    lock_path = repo / c.LOCK_FILE
    try:
        digests = lock_digests(lock_path)
    except OSError:
        digests = {}
    log.add(
        "lock.raw_sha256",
        digests.get("sha256_raw") == c.LOCK_SHA256_RAW,
        f"requirements.lock.txt raw sha256: {digests.get('sha256_raw')}",
    )
    log.add(
        "lock.lf_sha256_and_lines",
        digests.get("sha256_lf") == c.LOCK_SHA256_LF and digests.get("lines") == c.LOCK_LINES,
        f"LF sha256={digests.get('sha256_lf')} lines={digests.get('lines')}",
    )

    return {
        "tool": "dataforge check-provenance",
        "all_valid": log.all_passed,
        "checks_total": log.total,
        "checks": log.checks,
        "checks_failed": log.failed_names,
        "failures": log.failures,
    }


def upstream_model_sha256(root: Path = c.REPO_ROOT) -> str:
    """Return the SHA-256 of the repository's frozen official entry point."""

    return sha256_file(root / c.PAPER_DIR / "bin" / "model.py")
