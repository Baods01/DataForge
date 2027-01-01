"""Integration and negative tests for the read-only archive verifier."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from dataforge import constants as c
from dataforge.integrity import absolute_paths_in, file_record, load_json, write_json
from dataforge.verify import verify_archive

REPO_ROOT = Path(__file__).resolve().parents[1]


def _copy_repo_inputs(workspace_tmp: Path) -> Path:
    """Copy only what archive-only verification reads."""

    shutil.copytree(REPO_ROOT / "configs", workspace_tmp / "configs")
    shutil.copytree(REPO_ROOT / "results", workspace_tmp / "results")
    shutil.copyfile(REPO_ROOT / c.LOCK_FILE, workspace_tmp / c.LOCK_FILE)
    return workspace_tmp


def _run_entry(root: Path, key: str) -> dict[str, Any]:
    manifest = load_json(root / c.ARCHIVE_MANIFEST)
    return next(entry for entry in manifest["runs"] if entry["key"] == key)


def test_all_six_archived_runs_verify_from_the_repository_alone() -> None:
    report = verify_archive(REPO_ROOT)

    assert report["mode"] == "archive-only"
    assert report["all_valid"] is True
    assert report["all_six_valid"] is True
    assert report["runs_checked"] == 6
    assert report["valid_runs"] == 6
    assert report["archive_checks_failed"] == []
    assert [run["key"] for run in report["runs"]] == list(c.RUN_KEYS)
    assert all(run["status"] == "valid" for run in report["runs"])
    assert all(not run["checks_failed"] for run in report["runs"])


def test_committed_verification_record_equals_a_live_archive_only_run() -> None:
    live = verify_archive(REPO_ROOT)
    committed = load_json(REPO_ROOT / c.ARCHIVE_VERIFICATION)

    assert committed == live


def test_manifest_and_records_contain_no_machine_absolute_paths() -> None:
    manifest = load_json(REPO_ROOT / c.ARCHIVE_MANIFEST)

    assert absolute_paths_in(manifest) == []
    for key in c.RUN_KEYS:
        record = load_json(REPO_ROOT / c.ARCHIVE_DIR / "runs" / key / "record.json")
        assert absolute_paths_in(record) == []
        assert record["command"][0] == ".venv/Scripts/python.exe"
        assert record["python_executable"] == ".venv/Scripts/python.exe"


def test_manifest_records_the_official_half_tie_for_mlp_seed_2_train() -> None:
    entry = _run_entry(REPO_ROOT, "mlp-seed-2")
    train = entry["recomputed_accuracy"]["train"]

    assert train["exact_half_ties"] == {"count": 1, "indices": [825], "labels": [0]}
    assert train["rule"] == c.PROBABILITY_RULE
    assert train["reported_score"] == entry["summary"]["scores"]["train"]
    assert train["abs_diff"] == 0.0


def test_tampered_summary_value_fails_the_cross_file_consistency_check(
    workspace_tmp: Path,
) -> None:
    root = _copy_repo_inputs(workspace_tmp)
    summary_path = root / c.ARCHIVE_DIR / "runs" / "mlp-seed-0" / "summary.json"
    summary = load_json(summary_path)
    summary["scores"]["val"] += 0.001
    write_json(summary_path, summary)
    manifest_path = root / c.ARCHIVE_MANIFEST
    manifest = load_json(manifest_path)
    entry = next(item for item in manifest["runs"] if item["key"] == "mlp-seed-0")
    entry["raw_files"]["summary.json"].update(file_record(summary_path))
    write_json(manifest_path, manifest)

    report = verify_archive(root, run_keys=["mlp-seed-0"])
    result = report["runs"][0]

    assert report["all_valid"] is False
    assert result["status"] == "invalid"
    assert result["checks"]["summary.scores_equal_report"] is False


def test_tampered_wall_clock_seconds_fails_the_timing_checks(workspace_tmp: Path) -> None:
    root = _copy_repo_inputs(workspace_tmp)
    record_path = root / c.ARCHIVE_DIR / "runs" / "mlp-seed-0" / "record.json"
    record = load_json(record_path)
    record["wall_clock_seconds"] = round(record["wall_clock_seconds"] + 1.0, 6)
    write_json(record_path, record)
    manifest_path = root / c.ARCHIVE_MANIFEST
    manifest = load_json(manifest_path)
    entry = next(item for item in manifest["runs"] if item["key"] == "mlp-seed-0")
    entry["records"]["record"].update(file_record(record_path))
    write_json(manifest_path, manifest)

    report = verify_archive(root, run_keys=["mlp-seed-0"])
    result = report["runs"][0]

    assert result["status"] == "invalid"
    assert result["checks"]["timing.perf_interval_matches_wall_clock"] is False
    assert result["checks"]["timing.manifest_matches_record"] is False
    assert result["checks"]["timing.wall_datetimes_ordered"] is True
    assert result["checks"]["timing.wall_interval_matches_wall_clock"] is False


def test_missing_predictions_file_is_rejected(workspace_tmp: Path) -> None:
    root = _copy_repo_inputs(workspace_tmp)
    (root / c.ARCHIVE_DIR / "runs" / "mlp-seed-0" / "predictions.npz").unlink()

    report = verify_archive(root, run_keys=["mlp-seed-0"])
    result = report["runs"][0]

    assert result["status"] == "invalid"
    assert result["checks"]["files.predictions.npz.exists"] is False
    assert "run.exception" in result["checks_failed"]


def test_changed_n_epochs_in_config_is_rejected(workspace_tmp: Path) -> None:
    root = _copy_repo_inputs(workspace_tmp)
    config_path = root / "configs" / "mlp-seed-0.toml"
    text = config_path.read_text(encoding="utf-8")
    assert "n_epochs = -1" in text
    config_path.write_text(text.replace("n_epochs = -1", "n_epochs = 1"), encoding="utf-8")

    report = verify_archive(root, run_keys=["mlp-seed-0"])
    result = report["runs"][0]

    assert result["status"] == "invalid"
    assert result["checks"]["config.manifest_matches_file"] is False
    assert result["checks"]["config.report_equals_official_toml"] is False
    assert result["checks"]["config.protocol_fields"] is False


def test_unknown_run_key_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown run keys"):
        verify_archive(REPO_ROOT, run_keys=["mlp-seed-9"])
