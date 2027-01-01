"""Checks that frozen upstream code, configs and the environment lock are intact."""

from __future__ import annotations

import tomllib
from pathlib import Path

from dataforge import constants as c
from dataforge.integrity import sha256_file
from dataforge.provenance import check_provenance, lock_digests

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_repository_inputs_pass_provenance_check() -> None:
    report = check_provenance(REPO_ROOT)

    assert report["all_valid"] is True
    assert report["checks_failed"] == []
    assert report["failures"] == {}


def test_configs_are_byte_identical_to_frozen_official_digests() -> None:
    for key, expected in c.FORMAL_CONFIG_SHA256.items():
        assert sha256_file(REPO_ROOT / "configs" / f"{key}.toml") == expected


def test_upstream_subset_matches_model_and_library_digests() -> None:
    for relative, expected in c.UPSTREAM_FILE_SHA256.items():
        assert sha256_file(REPO_ROOT / c.THIRD_PARTY_DIR / relative) == expected
    assert c.UPSTREAM_FILE_SHA256["paper/bin/model.py"] == c.EXPECTED_MODEL_SHA256


def test_lock_file_keeps_approved_raw_and_lf_digests() -> None:
    digests = lock_digests(REPO_ROOT / c.LOCK_FILE)

    assert digests["lines"] == 48
    assert digests["sha256_raw"] == c.LOCK_SHA256_RAW
    assert digests["sha256_lf"] == c.LOCK_SHA256_LF


def test_smoke_config_changes_only_n_epochs_from_official_mlp_seed_zero() -> None:
    official = tomllib.loads((REPO_ROOT / "configs" / "mlp-seed-0.toml").read_text("utf-8"))
    smoke = tomllib.loads((REPO_ROOT / c.NONFORMAL_SMOKE_CONFIG).read_text("utf-8"))

    assert official["n_epochs"] == -1
    assert smoke == {**official, "n_epochs": 1}
    assert c.NONFORMAL_SMOKE_SHA256 not in c.FORMAL_CONFIG_SHA256.values()
