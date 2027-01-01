"""Integration and negative tests for the read-only rerun verifier.

The fixtures use only the six frozen archived runs already in ``results/formal``:
each synthetic rerun copies the archived official outputs and writes the
records/logs the fixed-entry runner would write. No training is launched and no
new seeds are introduced. Real local frozen labels, when present, are copied
into two optional tests to exercise independent ``np.round`` recomputation.
"""

from __future__ import annotations

import datetime as dt
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dataforge import constants as c
from dataforge.cli import main
from dataforge.integrity import absolute_paths_in, file_record, load_json, sha256_file, write_json
from dataforge.rerun import (
    REQUIRED_OUTPUT_FILES,
    RERUN_EXPERIMENT,
    RERUN_OUTPUT_ROOT,
    RERUN_RECORDS_ROOT,
    verify_rerun,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_LABELS = REPO_ROOT / c.PAPER_DIR / "data" / c.DATASET_NAME
RERUN_TIME = "0:00:10.000000"
HAVE_REAL_LABELS = all(
    (REAL_LABELS / f"Y_{split}.npy").is_file() for split in ("train", "val", "test")
)


def _rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _build_rerun_fixture(
    root: Path,
    *,
    include_labels: bool = False,
    records_root_rel: str = RERUN_RECORDS_ROOT,
    output_root_rel: str = RERUN_OUTPUT_ROOT,
    experiment: str = RERUN_EXPERIMENT,
) -> None:
    """Create a repository-shaped fixture whose reruns reuse frozen archived outputs."""

    shutil.copytree(REPO_ROOT / "configs", root / "configs")
    shutil.copyfile(REPO_ROOT / c.LOCK_FILE, root / c.LOCK_FILE)
    shutil.copytree(
        REPO_ROOT / "third_party",
        root / "third_party",
        ignore=shutil.ignore_patterns("exp", "data", "cache", "__pycache__"),
    )
    shutil.copytree(REPO_ROOT / c.ARCHIVE_DIR, root / c.ARCHIVE_DIR)
    records_root = root / records_root_rel
    outputs_root = root / output_root_rel
    if include_labels and HAVE_REAL_LABELS:
        labels_dir = root / c.PAPER_DIR / "data" / c.DATASET_NAME
        labels_dir.mkdir(parents=True)
        for split in ("train", "val", "test"):
            shutil.copyfile(REAL_LABELS / f"Y_{split}.npy", labels_dir / f"Y_{split}.npy")

    for index, key in enumerate(c.RUN_KEYS):
        method, seed = c.FORMAL_ORDER[index]
        archived_dir = root / c.ARCHIVE_DIR / "runs" / key
        report = load_json(archived_dir / "report.json")
        summary = load_json(archived_dir / "summary.json")
        report["time"] = RERUN_TIME
        summary["time"] = RERUN_TIME
        run_dir = outputs_root / method / f"seed-{seed}-evaluation" / "0"
        run_dir.mkdir(parents=True)
        write_json(run_dir / "report.json", report)
        write_json(run_dir / "summary.json", summary)
        shutil.copyfile(archived_dir / "predictions.npz", run_dir / "predictions.npz")
        (run_dir / "DONE").write_bytes(b"")

        record_dir = records_root / key
        record_dir.mkdir(parents=True)
        stdout_path = record_dir / "stdout.log"
        stderr_path = record_dir / "stderr.log"
        banner = f"exp\\{experiment}\\{method}\\seed-{seed}-evaluation\\0"
        stdout_path.write_text(
            f"[>>>] {banner} | 2027-01-02 05:00:00.000000\n"
            f"[<<<] {banner} | 2027-01-02 05:00:10.000000\n",
            encoding="utf-8",
            newline="\n",
        )
        stderr_path.write_text(
            f"Creating the output\nUsing cached dataset: {c.CACHE_NAME}\nAMP enabled: True\n",
            encoding="utf-8",
            newline="\n",
        )
        output_rel = _rel(run_dir, root)
        expected_config = c.FORMAL_CONFIG_SHA256[key]
        command = [
            ".venv/Scripts/python.exe",
            "bin/model.py",
            f"configs/{key}.toml",
            "--output",
            output_rel,
        ]
        wall = 10.5 + index
        perf_start = 1000.0 + index * 100.0
        wall_start = f"2027-01-02T05:00:{index:02d}+08:00"
        wall_end = dt.datetime.fromisoformat(wall_start) + dt.timedelta(seconds=wall)
        record: dict[str, Any] = {
            "record_version": 1,
            "profile": "formal",
            "nonformal": False,
            "run_key": key,
            "run_index": index,
            "method": method,
            "seed": seed,
            "order": list(c.RUN_KEYS),
            "order_required_completed": list(c.RUN_KEYS[:index]),
            "cwd": c.PAPER_DIR,
            "python_executable": ".venv/Scripts/python.exe",
            "command": command,
            "command_line": subprocess.list2cmdline(command),
            "env_overrides": {"PYTHONUTF8": "1"},
            "config": {
                "path": f"configs/{key}.toml",
                "sha256": expected_config,
                "kind": "official-formal",
                "official_sha256": expected_config,
            },
            "upstream_commit": c.UPSTREAM_COMMIT,
            "model_py_sha256": c.EXPECTED_MODEL_SHA256,
            "timer": c.WALL_TIMER_DESCRIPTION,
            "output_dir": output_rel,
            "parent_dirs_created": [],
            "stdout_path": _rel(stdout_path, root),
            "stderr_path": _rel(stderr_path, root),
            "exit_code": 0,
            "wall_clock_seconds": wall,
            "wall_clock_perf_start": perf_start,
            "wall_clock_perf_end": perf_start + wall,
            "wall_start": wall_start,
            "wall_end": wall_end.isoformat(),
            "recorded_at": wall_end.isoformat(),
            "post_exit_observation": {
                "DONE_exists": True,
                "report_json_exists": True,
                **{f"stdout_{name}": value for name, value in file_record(stdout_path).items()},
                **{f"stderr_{name}": value for name, value in file_record(stderr_path).items()},
            },
        }
        write_json(record_dir / "record.json", record)


def _fixture(workspace_tmp: Path, name: str, *, include_labels: bool = False) -> Path:
    root = workspace_tmp / name
    _build_rerun_fixture(root, include_labels=include_labels)
    return root


def _output_dir(root: Path, key: str) -> Path:
    method, seed = key.split("-seed-")
    return root / RERUN_OUTPUT_ROOT / method / f"seed-{seed}-evaluation" / "0"


def _record_dir(root: Path, key: str) -> Path:
    return root / RERUN_RECORDS_ROOT / key


def _run(report: dict[str, Any], key: str) -> dict[str, Any]:
    return next(run for run in report["runs"] if run["key"] == key)


def test_six_synthetic_reruns_pass_and_match_the_archived_results(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "consistent")
    report = verify_rerun(root)

    assert report["kind"] == "dataforge.rerun-verification"
    assert report["verdict_code"] == "consistent"
    assert report["verdict"] == "一致"
    assert report["exit_code"] == 0
    assert report["all_six_valid"] is True
    assert report["all_comparisons_identical"] is True
    assert report["valid_runs"] == 6
    assert report["runs_checked"] == 6
    assert [run["key"] for run in report["runs"]] == list(c.RUN_KEYS)
    assert report["global_checks_failed"] == []
    assert report["differing_runs"] == []
    assert report["labels"]["recomputed_from_predictions"] is False
    assert absolute_paths_in(report) == []
    assert all(run["status"] == "valid" and run["checks_failed"] == [] for run in report["runs"])
    for run in report["runs"]:
        comparison = run["comparison"]
        assert comparison["status"] == "identical"
        assert comparison["differing_fields"] == []
        accuracy = comparison["test_accuracy"]
        assert accuracy["equal"] is True
        assert accuracy["rerun_decimal"] == accuracy["archived_decimal"]
        assert accuracy["rerun_percent"] == accuracy["archived_percent"]
        assert accuracy["rerun_percent"] == accuracy["rerun_decimal"] * 100.0
        assert accuracy["difference_decimal"] == 0.0
        assert accuracy["difference_pp"] == 0.0
        assert comparison["n_parameters"]["equal"] is True
        assert comparison["n_parameters"]["difference"] == 0
        assert comparison["predictions"]["all_splits_bitwise_equal"] is True
        assert comparison["predictions"]["file_bytes_identical"] is True
        assert run["timing"]["wall_clock_seconds"] != run["timing"]["archived_wall_clock_seconds"]
        official = run["timing"]["official_report_time"]
        assert official["rerun"] == RERUN_TIME
        assert official["rerun"] != official["archived"]

    tabm_seed_1 = _run(report, "tabm-seed-1")
    archived_report = load_json(REPO_ROOT / c.ARCHIVE_DIR / "runs" / "tabm-seed-1" / "report.json")
    assert (
        tabm_seed_1["comparison"]["test_accuracy"]["rerun_decimal"]
        == archived_report["metrics"]["test"]["accuracy"]
    )
    assert tabm_seed_1["comparison"]["n_parameters"]["rerun"] == 896576


def test_missing_record_file_invalidates_that_run(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "missing-record")
    (_record_dir(root, "tabm-seed-2") / "record.json").unlink()

    report = verify_rerun(root)
    bad = _run(report, "tabm-seed-2")

    assert report["all_six_valid"] is False
    assert report["verdict_code"] == "invalid"
    assert report["verdict"] == "核验未通过"
    assert report["exit_code"] == 1
    assert bad["status"] == "invalid"
    assert "record.file_exists" in bad["checks_failed"]
    assert bad["comparison"]["status"] == "not_comparable"
    assert report["global_checks_failed"] == []
    assert all(_run(report, key)["status"] == "valid" for key in c.RUN_KEYS if key != "tabm-seed-2")


def test_custom_rerun_roots_are_honored(workspace_tmp: Path) -> None:
    root = workspace_tmp / "custom-roots"
    records_root = ".work/dataforge/runs/repro-v2"
    output_root = "third_party/tabm/paper/exp/dataforge-repro-v2"
    _build_rerun_fixture(
        root,
        records_root_rel=records_root,
        output_root_rel=output_root,
        experiment="dataforge-repro-v2",
    )

    default_report = verify_rerun(root)
    report = verify_rerun(root, records_root=records_root, output_root=output_root)

    assert default_report["verdict_code"] == "invalid"
    assert "records.root_exists" in default_report["global_checks_failed"]
    assert "outputs.root_exists" in default_report["global_checks_failed"]
    assert report["verdict_code"] == "consistent"
    assert report["exit_code"] == 0
    assert report["inputs"]["records_root"] == records_root
    assert report["inputs"]["output_root"] == output_root
    assert all(run["status"] == "valid" for run in report["runs"])


def test_missing_run_directory_fails_the_exact_run_set(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "missing-run-dir")
    shutil.rmtree(_record_dir(root, "mlp-seed-1"))

    report = verify_rerun(root)

    assert "records.run_set_exact" in report["global_checks_failed"]
    assert report["all_six_valid"] is False
    assert report["exit_code"] == 1
    assert "record.file_exists" in _run(report, "mlp-seed-1")["checks_failed"]
    assert all(run["status"] == "invalid" for run in report["runs"])


def test_nonzero_exit_code_is_rejected(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "nonzero-exit")
    path = _record_dir(root, "mlp-seed-2") / "record.json"
    record = load_json(path)
    record["exit_code"] = 7
    write_json(path, record)

    report = verify_rerun(root)
    bad = _run(report, "mlp-seed-2")

    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert bad["status"] == "invalid"
    assert "record.exit_code_zero" in bad["checks_failed"]
    assert bad["comparison"]["status"] == "not_comparable"


def test_wrong_order_metadata_is_rejected(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "wrong-order")
    path = _record_dir(root, "tabm-seed-1") / "record.json"
    record = load_json(path)
    record["run_index"] = 0
    record["order_required_completed"] = []
    write_json(path, record)

    report = verify_rerun(root)
    bad = _run(report, "tabm-seed-1")

    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert "record.identity_and_order" in bad["checks_failed"]
    assert "record.order_required_completed" in bad["checks_failed"]


def test_tampered_config_is_rejected(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "tampered-config")
    config_path = root / "configs" / "tabm-seed-0.toml"
    text = config_path.read_text(encoding="utf-8")
    assert "n_epochs = -1" in text
    config_path.write_text(text.replace("n_epochs = -1", "n_epochs = 1"), encoding="utf-8")

    report = verify_rerun(root)
    bad = _run(report, "tabm-seed-0")

    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert bad["status"] == "invalid"
    for name in (
        "config.frozen_digest",
        "config.protocol_fields",
        "report.config_equals_frozen_toml",
    ):
        assert name in bad["checks_failed"]


def test_record_source_hash_mismatch_is_rejected(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "record-source-hash")
    path = _record_dir(root, "mlp-seed-0") / "record.json"
    record = load_json(path)
    record["model_py_sha256"] = "0" * 64
    write_json(path, record)

    report = verify_rerun(root)
    bad = _run(report, "mlp-seed-0")

    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert "record.source_hashes" in bad["checks_failed"]
    assert "provenance.frozen_inputs" not in report["global_checks_failed"]


def test_tampered_upstream_source_fails_global_provenance(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "upstream-source")
    model_py = root / "third_party" / "tabm" / "paper" / "bin" / "model.py"
    model_py.write_text(
        model_py.read_text(encoding="utf-8") + "\n# tampered\n", encoding="utf-8", newline="\n"
    )

    report = verify_rerun(root)

    assert "provenance.frozen_inputs" in report["global_checks_failed"]
    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert all(run["status"] == "invalid" for run in report["runs"])


def test_report_summary_inconsistency_is_rejected(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "summary-inconsistency")
    path = _output_dir(root, "mlp-seed-1") / "summary.json"
    summary = load_json(path)
    summary["scores"]["val"] += 0.001
    write_json(path, summary)

    report = verify_rerun(root)
    bad = _run(report, "mlp-seed-1")

    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert bad["status"] == "invalid"
    assert "summary.scores_equal_report" in bad["checks_failed"]
    assert "summary.scores" in bad["comparison"]["differing_fields"]


def test_accuracy_difference_against_archive_is_reported_as_different(
    workspace_tmp: Path,
) -> None:
    root = _fixture(workspace_tmp, "accuracy-difference")
    key = "mlp-seed-0"
    delta = 0.001
    report_path = _output_dir(root, key) / "report.json"
    summary_path = _output_dir(root, key) / "summary.json"
    rerun_report = load_json(report_path)
    rerun_summary = load_json(summary_path)
    rerun_report["metrics"]["test"]["accuracy"] += delta
    rerun_report["metrics"]["test"]["score"] += delta
    rerun_summary["scores"]["test"] += delta
    write_json(report_path, rerun_report)
    write_json(summary_path, rerun_summary)

    report = verify_rerun(root)
    run = _run(report, key)

    assert run["status"] == "valid"
    assert run["checks_failed"] == []
    assert report["all_six_valid"] is True
    assert run["comparison"]["status"] == "different"
    accuracy = run["comparison"]["test_accuracy"]
    assert accuracy["equal"] is False
    assert accuracy["difference_decimal"] == pytest.approx(delta, abs=1e-15)
    assert accuracy["difference_pp"] == pytest.approx(delta * 100.0, abs=1e-12)
    assert accuracy["rerun_decimal"] == pytest.approx(accuracy["archived_decimal"] + delta)
    assert accuracy["rerun_percent"] != accuracy["archived_percent"]
    for name in ("test_accuracy", "report.metrics", "summary.scores"):
        assert name in run["comparison"]["differing_fields"]
    assert report["verdict_code"] == "different"
    assert report["verdict"] == "有差异"
    assert report["exit_code"] == 1
    assert report["differing_runs"] == [key]
    assert all(
        _run(report, other)["comparison"]["status"] == "identical"
        for other in c.RUN_KEYS
        if other != key
    )


def test_parameter_count_difference_is_flagged_in_comparison(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "parameter-difference")
    key = "mlp-seed-1"
    report_path = _output_dir(root, key) / "report.json"
    summary_path = _output_dir(root, key) / "summary.json"
    rerun_report = load_json(report_path)
    rerun_summary = load_json(summary_path)
    rerun_report["n_parameters"] += 1
    rerun_summary["n_parameters"] += 1
    write_json(report_path, rerun_report)
    write_json(summary_path, rerun_summary)

    report = verify_rerun(root)
    run = _run(report, key)
    parameters = run["comparison"]["n_parameters"]

    assert parameters["equal"] is False
    assert parameters["difference"] == 1
    assert parameters["rerun"] == 193107
    assert parameters["archived"] == 193106
    for name in ("n_parameters", "report.n_parameters", "summary.n_parameters"):
        assert name in run["comparison"]["differing_fields"]
    assert run["status"] == "invalid"
    assert "report.n_parameters" in run["checks_failed"]
    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1


def test_prediction_array_difference_is_not_masked(workspace_tmp: Path) -> None:
    root = _fixture(workspace_tmp, "prediction-difference")
    key = "tabm-seed-2"
    predictions_path = _output_dir(root, key) / "predictions.npz"
    with np.load(predictions_path, allow_pickle=False) as loaded:
        arrays = {name: np.array(loaded[name], copy=True) for name in loaded.files}
    arrays["test"][0] = np.float32(1.0 - float(arrays["test"][0]))
    np.savez(predictions_path, **arrays)

    report = verify_rerun(root)
    run = _run(report, key)
    predictions = run["comparison"]["predictions"]

    assert run["status"] == "valid"
    assert run["checks_failed"] == []
    assert predictions["all_splits_bitwise_equal"] is False
    assert predictions["splits"]["test"]["bitwise_equal"] is False
    assert predictions["splits"]["test"]["max_abs_difference"] > 0.0
    assert predictions["splits"]["train"]["bitwise_equal"] is True
    assert predictions["file_bytes_identical"] is False
    assert "predictions.test" in run["comparison"]["differing_fields"]
    assert report["all_six_valid"] is True
    assert report["verdict_code"] == "different"
    assert report["exit_code"] == 1
    assert report["differing_runs"] == [key]


@pytest.mark.skipif(not HAVE_REAL_LABELS, reason="local frozen labels are not present")
def test_local_frozen_labels_enable_independent_accuracy_recomputation(
    workspace_tmp: Path,
) -> None:
    root = _fixture(workspace_tmp, "with-labels", include_labels=True)

    report = verify_rerun(root)

    assert report["labels"]["recomputed_from_predictions"] is True
    assert report["verdict_code"] == "consistent"
    assert report["exit_code"] == 0
    for run in report["runs"]:
        local = run["local_labels_recompute"]
        assert local["performed"] is True
        assert local["equals_report"] is True
        for split in ("train", "val", "test"):
            assert (
                local["recomputed_accuracy_decimal"][split]
                == run["comparison"]["metrics"][split]["rerun"]["accuracy"]
            )
            assert (
                local["recomputed_accuracy_decimal"][split]
                == run["comparison"]["metrics"][split]["archived"]["accuracy"]
            )


@pytest.mark.skipif(not HAVE_REAL_LABELS, reason="local frozen labels are not present")
def test_local_labels_detect_prediction_tamper_that_breaks_reported_accuracy(
    workspace_tmp: Path,
) -> None:
    root = _fixture(workspace_tmp, "labels-detect", include_labels=True)
    key = "tabm-seed-0"
    predictions_path = _output_dir(root, key) / "predictions.npz"
    with np.load(predictions_path, allow_pickle=False) as loaded:
        arrays = {name: np.array(loaded[name], copy=True) for name in loaded.files}
    arrays["test"] = np.float32(1.0) - arrays["test"]
    np.savez(predictions_path, **arrays)

    report = verify_rerun(root)
    run = _run(report, key)

    assert run["status"] == "invalid"
    assert "labels.test.np_round_accuracy_equals_report" in run["checks_failed"]
    assert run["local_labels_recompute"]["performed"] is True
    assert run["local_labels_recompute"]["equals_report"] is False
    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1


@pytest.mark.parametrize("artifact", REQUIRED_OUTPUT_FILES)
def test_missing_rerun_artifact_is_rejected(workspace_tmp: Path, artifact: str) -> None:
    root = _fixture(workspace_tmp, f"missing-{artifact.replace('.', '-')}")
    (_output_dir(root, "mlp-seed-0") / artifact).unlink()

    report = verify_rerun(root)
    bad = _run(report, "mlp-seed-0")

    assert report["verdict_code"] == "invalid"
    assert report["exit_code"] == 1
    assert bad["status"] == "invalid"
    assert f"files.{artifact}.exists" in bad["checks_failed"]
    assert "run.exception" in bad["checks_failed"]


def _snapshot(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_cli_verify_rerun_writes_deterministic_json_and_is_read_only(
    workspace_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _fixture(workspace_tmp, "cli-consistent")
    output = workspace_tmp / "cli-rerun-report.json"
    before = _snapshot(root)

    exit_code = main(["verify-rerun", "--root", str(root), "--output", str(output)])
    captured = capsys.readouterr().out

    assert exit_code == 0
    assert "RESULT: CONSISTENT" in captured
    assert "Rerun verification: runs 6/6 valid" in captured
    assert "wall clock (observation only, never a pass criterion)" in captured
    for key in c.RUN_KEYS:
        assert key in captured
    saved = load_json(output)
    assert saved["verdict_code"] == "consistent"
    assert saved["exit_code"] == 0
    assert saved == verify_rerun(root)
    assert _snapshot(root) == before


def test_cli_returns_one_for_invalid_and_different_reruns(
    workspace_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    invalid_root = _fixture(workspace_tmp, "cli-invalid")
    record_path = _record_dir(invalid_root, "tabm-seed-2") / "record.json"
    record = load_json(record_path)
    record["exit_code"] = 1
    write_json(record_path, record)

    assert main(["verify-rerun", "--root", str(invalid_root)]) == 1
    invalid_output = capsys.readouterr().out
    assert "RESULT: INVALID" in invalid_output
    assert "record.exit_code_zero" in invalid_output

    different_root = _fixture(workspace_tmp, "cli-different")
    report_path = _output_dir(different_root, "mlp-seed-0") / "report.json"
    summary_path = _output_dir(different_root, "mlp-seed-0") / "summary.json"
    rerun_report = load_json(report_path)
    rerun_summary = load_json(summary_path)
    rerun_report["metrics"]["test"]["accuracy"] += 0.001
    rerun_report["metrics"]["test"]["score"] += 0.001
    rerun_summary["scores"]["test"] += 0.001
    write_json(report_path, rerun_report)
    write_json(summary_path, rerun_summary)

    assert main(["verify-rerun", "--root", str(different_root)]) == 1
    different_output = capsys.readouterr().out
    assert "RESULT: DIFFERENT" in different_output
    assert "differing fields: test_accuracy, report.metrics, summary.scores" in different_output
