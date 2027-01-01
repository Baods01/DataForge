"""Unit and integration tests for the read-only analysis evidence package."""

from __future__ import annotations

import json
import math
import shutil
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from dataforge import constants as c
from dataforge.analyze import (
    OUTPUT_FILES,
    grade_result,
    run_analysis,
    seed_differences,
    summarize_values,
)
from dataforge.cli import build_parser
from dataforge.integrity import absolute_paths_in, load_json, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]
LABELS_DIR = REPO_ROOT / c.PAPER_DIR / "data" / c.DATASET_NAME
GRADE_ZH = {
    "supported": "支持",
    "partially_supported": "部分支持",
    "not_supported": "不支持",
    "insufficient_evidence": "证据不足",
}


@pytest.mark.parametrize(
    ("D_pp", "W", "evidence_valid", "n_paired", "expected"),
    [
        (0.65, 2, True, 3, "supported"),
        (0.65, 3, True, 3, "supported"),
        (1.30, 2, True, 3, "supported"),
        (0.6499, 3, True, 3, "partially_supported"),
        (0.65, 1, True, 3, "partially_supported"),
        (1.0, 1, True, 3, "partially_supported"),
        (0.0001, 1, True, 3, "partially_supported"),
        (0.0, 0, True, 3, "not_supported"),
        (0.0, 2, True, 3, "not_supported"),
        (-0.0001, 0, True, 3, "not_supported"),
        (-1.5, 1, True, 3, "not_supported"),
        (0.65, 2, False, 3, "insufficient_evidence"),
        (2.0, 3, True, 2, "insufficient_evidence"),
        (None, 3, True, 3, "insufficient_evidence"),
    ],
)
def test_grade_result_covers_every_branch_and_threshold(
    D_pp: float | None,
    W: int,
    evidence_valid: bool,
    n_paired: int,
    expected: str,
) -> None:
    result = grade_result(D_pp, W, evidence_valid, n_paired_seeds=n_paired)

    assert result["grade"] == expected
    assert result["grade_zh"] == GRADE_ZH[expected]
    assert result["evidence_valid"] is evidence_valid
    assert result["thresholds"] == {"D_pp_min_inclusive": 0.65, "W_min": 2}


def test_exact_support_boundary_from_accuracy_differences_is_not_lost_to_floating_point() -> None:
    mlp = {0: 0.7, 1: 0.7, 2: 0.7}
    tabm = {0: 0.7065, 1: 0.7065, 2: 0.7065}

    rows, D_pp, W = seed_differences(mlp, tabm)

    assert D_pp == pytest.approx(0.65, abs=1e-12)
    assert W == 3
    assert [row["difference_pp"] for row in rows] == pytest.approx([0.65, 0.65, 0.65])
    assert grade_result(D_pp, W, True)["grade"] == "supported"

    _, just_below, _ = seed_differences(mlp, {seed: 0.70649 for seed in mlp})
    assert just_below == pytest.approx(0.649, abs=1e-9)
    assert grade_result(just_below, 3, True)["grade"] == "partially_supported"


def test_w_counts_only_strictly_higher_seeds_and_ignores_ties() -> None:
    rows, D_pp, W = seed_differences({0: 0.8, 1: 0.8, 2: 0.8}, {0: 0.81, 1: 0.81, 2: 0.8})

    assert [row["tabm_higher"] for row in rows] == [True, True, False]
    assert [row["tie"] for row in rows] == [False, False, True]
    assert W == 2
    assert D_pp == pytest.approx((0.01 + 0.01 + 0.0) / 3 * 100)
    assert grade_result(D_pp, W, True)["grade"] == "supported"

    _, _, only_one = seed_differences({0: 0.8, 1: 0.8, 2: 0.8}, {0: 0.82, 1: 0.8, 2: 0.8})
    assert only_one == 1
    assert grade_result(0.6667, only_one, True)["grade"] == "partially_supported"


def test_mean_sample_std_with_n_minus_one_and_range() -> None:
    values = [0.7, 0.8, 0.9]
    result = summarize_values(values)

    assert result["n"] == 3
    assert result["values"] == values
    assert result["mean"] == pytest.approx(0.8)
    assert result["sample_std"] == pytest.approx(statistics.stdev(values))
    assert result["sample_std"] == pytest.approx(0.1)
    assert result["min"] == pytest.approx(0.7)
    assert result["max"] == pytest.approx(0.9)
    assert result["range"] == pytest.approx(0.2)
    assert "median" not in result

    # The n-1 denominator is what distinguishes this from the population std.
    four = [1.0, 2.0, 3.0, 4.0]
    sample = summarize_values(four)
    assert sample["sample_std"] == pytest.approx(math.sqrt(5 / 3))
    assert sample["sample_std"] != pytest.approx(statistics.pstdev(four))

    with_median = summarize_values([8.0, 10.0, 12.0], include_median=True)
    assert with_median["median"] == pytest.approx(10.0)

    single = summarize_values([0.5], include_median=True)
    assert single["mean"] == pytest.approx(0.5)
    assert single["sample_std"] is None
    assert single["range"] == pytest.approx(0.0)
    assert single["median"] == pytest.approx(0.5)

    empty = summarize_values([])
    assert empty["n"] == 0
    assert empty["mean"] is None
    assert empty["sample_std"] is None
    assert empty["range"] is None


def test_differences_are_converted_to_percentage_points() -> None:
    mlp = {0: 0.70, 1: 0.71, 2: 0.72}
    tabm = {0: 0.71, 1: 0.72, 2: 0.73}

    rows, D_pp, W = seed_differences(mlp, tabm)

    for row in rows:
        assert row["difference_decimal"] == pytest.approx(0.01)
        assert row["difference_pp"] == pytest.approx(1.0)
        assert row["difference_pp"] == pytest.approx(row["difference_decimal"] * 100.0)
        assert row["tabm_higher"] is True
    assert D_pp == pytest.approx(1.0)
    assert W == 3

    negative_rows, negative_D, negative_W = seed_differences(
        {0: 0.8, 1: 0.8, 2: 0.8}, {0: 0.78, 1: 0.79, 2: 0.80}
    )
    assert [row["difference_pp"] for row in negative_rows] == pytest.approx([-2.0, -1.0, 0.0])
    assert negative_D == pytest.approx(-1.0)
    assert negative_W == 0
    assert grade_result(negative_D, negative_W, True)["grade"] == "not_supported"


def test_only_seeds_zero_one_two_enter_the_differences() -> None:
    mlp = {0: 0.80, 1: 0.81, 2: 0.82, 9: 0.10}
    tabm = {0: 0.81, 1: 0.82, 2: 0.83, 9: 0.99}

    rows, D_pp, W = seed_differences(mlp, tabm)

    assert [row["seed"] for row in rows] == [0, 1, 2]
    assert W == 3
    assert D_pp == pytest.approx(1.0)

    partial_rows, _, partial_W = seed_differences({0: 0.8, 1: 0.8}, {0: 0.8, 1: 0.9})
    assert [row["seed"] for row in partial_rows] == [0, 1]
    assert partial_W == 1


def test_existing_cli_commands_remain_and_analyze_is_registered() -> None:
    parser = build_parser()

    analyze = parser.parse_args(["analyze"])
    assert analyze.command == "analyze"
    assert analyze.labels_dir is None
    assert analyze.output_dir is None

    verify = parser.parse_args(["verify"])
    assert verify.command == "verify"
    assert parser.parse_args(["check-provenance"]).command == "check-provenance"
    assert parser.parse_args(["run", "--method", "mlp", "--seed", "0"]).command == "run"


def test_analysis_uses_all_six_runs_and_writes_every_output(workspace_tmp: Path) -> None:
    output_dir = workspace_tmp / "analysis"

    summary = run_analysis(root=REPO_ROOT, output_dir=output_dir)

    assert summary["kind"] == "dataforge.formal-analysis"
    assert summary["evidence_validity"]["all_valid"] is True
    assert summary["evidence_validity"]["all_six_valid"] is True
    assert summary["evidence_validity"]["valid_runs"] == 6
    assert [run["run_key"] for run in summary["runs"]] == list(c.RUN_KEYS)
    assert all(run["status"] == "valid" for run in summary["runs"])
    assert all(run["issues"] == [] for run in summary["runs"])
    for method in c.METHODS:
        block = summary["methods"][method]
        assert block["n_valid_runs"] == 3
        assert block["seeds"] == [0, 1, 2]
        assert block["test_accuracy"]["decimal"]["n"] == 3
        assert block["test_accuracy"]["percent"]["n"] == 3

    accuracy = {
        (run["method"], run["seed"]): run["test_accuracy_decimal"] for run in summary["runs"]
    }
    mlp_values = [accuracy[("mlp", seed)] for seed in c.SEEDS]
    tabm_values = [accuracy[("tabm", seed)] for seed in c.SEEDS]
    diffs = [(tabm - mlp) * 100.0 for mlp, tabm in zip(mlp_values, tabm_values, strict=True)]

    # Every valid seed contributes to the mean/std/range and to D/W.
    for method, values in (("mlp", mlp_values), ("tabm", tabm_values)):
        block = summary["methods"][method]["test_accuracy"]
        assert block["decimal"]["mean"] == pytest.approx(math.fsum(values) / 3)
        assert block["decimal"]["sample_std"] == pytest.approx(statistics.stdev(values))
        assert block["decimal"]["range"] == pytest.approx(max(values) - min(values))
        assert block["percent"]["values"] == pytest.approx([value * 100.0 for value in values])
        assert block["decimal"]["mean"] != pytest.approx(max(values))

    assert summary["comparison"]["n_paired_seeds"] == 3
    assert summary["comparison"]["D_pp"] == pytest.approx(math.fsum(diffs) / 3)
    assert summary["comparison"]["D_pp"] == pytest.approx(2.545003103662321)
    assert summary["comparison"]["W"] == 3
    assert summary["grading"]["grade"] == "supported"
    assert summary["grading"]["grade_zh"] == "支持"
    assert [row["seed"] for row in summary["comparison"]["seed_differences"]] == [0, 1, 2]
    assert [row["difference_pp"] for row in summary["comparison"]["seed_differences"]] == (
        pytest.approx(diffs)
    )
    assert all(row["counted_for_grading"] for row in summary["comparison"]["seed_differences"])

    # Efficiency values come from report/summary/record, and are consistent per method.
    assert summary["methods"]["mlp"]["n_parameters"]["values"] == [193106, 193106, 193106]
    assert summary["methods"]["tabm"]["n_parameters"]["values"] == [896576, 896576, 896576]
    expected_wall = {
        "mlp": [8.514328, 13.155848, 9.370287],
        "tabm": [13.07828, 14.322489, 13.302175],
    }
    for method, values in expected_wall.items():
        block = summary["methods"][method]["wall_clock_seconds"]
        assert block["values"] == values
        assert block["median"] == pytest.approx(statistics.median(values))
    parameter_ratio = summary["comparison"]["n_parameters"]["ratio_tabm_over_mlp"]
    assert parameter_ratio["numerator"]["value"] == 896576
    assert parameter_ratio["denominator"]["value"] == 193106
    assert parameter_ratio["ratio"] == pytest.approx(896576 / 193106)
    wall_ratio = summary["comparison"]["wall_clock"]["median_ratio_tabm_over_mlp"]
    assert wall_ratio["numerator"]["value"] == pytest.approx(13.302175)
    assert wall_ratio["denominator"]["value"] == pytest.approx(9.370287)
    assert wall_ratio["ratio"] == pytest.approx(13.302175 / 9.370287)
    assert wall_ratio["numerator"]["method"] == "tabm"
    assert wall_ratio["denominator"]["method"] == "mlp"
    assert summary["methods"]["mlp"]["official_report_time_secondary"]["role"] == (
        "secondary_corroboration_only"
    )
    assert summary["methods"]["mlp"]["official_report_time_secondary"]["seconds"] == (
        pytest.approx([5.30321, 9.889599, 6.138969])
    )

    # Both literature references are present, separate and not marked as local results.
    references = summary["literature_references"]
    assert len(references) == 2
    assert all(reference["is_local_result"] is False for reference in references)
    assert references[0]["mlp"]["reported"] == "0.7778±0.0153"
    assert references[0]["tabm"]["reported"] == "0.7943±0.0124"
    assert references[1]["mlp"]["reported"] == "0.790068±0.013063"
    assert references[1]["tabm"]["reported"] == "0.803104±0.006314"

    # The generated evidence package contains no machine-absolute paths.
    assert absolute_paths_in(summary) == []

    assert summary["outputs"] == list(OUTPUT_FILES)
    for name in OUTPUT_FILES:
        path = output_dir / name
        assert path.is_file(), name
        assert path.stat().st_size > 0, name
    assert load_json(output_dir / "summary.json") == summary
    readme = (output_dir / "README.md").read_text(encoding="utf-8")
    assert "定级：支持" in readme
    assert "results/formal" in readme


def test_analyze_rerun_is_byte_identical(workspace_tmp: Path) -> None:
    first = workspace_tmp / "first"
    second = workspace_tmp / "second"

    run_analysis(root=REPO_ROOT, output_dir=first)
    run_analysis(root=REPO_ROOT, output_dir=second)

    for name in OUTPUT_FILES:
        assert sha256_file(first / name) == sha256_file(second / name), name


def _copy_minimal_repo(workspace_tmp: Path) -> Path:
    root = workspace_tmp / "repo"
    (root / "results").mkdir(parents=True)
    shutil.copytree(REPO_ROOT / c.ARCHIVE_DIR, root / c.ARCHIVE_DIR)
    shutil.copytree(REPO_ROOT / "configs", root / "configs")
    shutil.copyfile(REPO_ROOT / c.LOCK_FILE, root / c.LOCK_FILE)
    return root


def test_missing_key_record_grades_insufficient_evidence(workspace_tmp: Path) -> None:
    root = _copy_minimal_repo(workspace_tmp)
    missing = root / c.ARCHIVE_DIR / "runs" / "mlp-seed-1" / "record.json"
    missing.unlink()
    output_dir = workspace_tmp / "analysis"

    summary = run_analysis(root=root, output_dir=output_dir)

    assert summary["evidence_validity"]["all_valid"] is False
    assert summary["evidence_validity"]["all_six_valid"] is False
    assert summary["evidence_validity"]["valid_runs"] == 5
    assert summary["evidence_validity"]["runs_checked"] == 6
    invalid = [run for run in summary["runs"] if run["status"] == "invalid"]
    assert [run["run_key"] for run in invalid] == ["mlp-seed-1"]
    assert invalid[0]["issues"]
    assert invalid[0]["test_accuracy_decimal"] is None
    assert summary["methods"]["mlp"]["n_valid_runs"] == 2
    assert summary["methods"]["tabm"]["n_valid_runs"] == 3
    assert summary["grading"]["grade"] == "insufficient_evidence"
    assert summary["grading"]["grade_zh"] == "证据不足"
    assert summary["tradeoff"]["answer_zh"].startswith("证据不足")
    assert not any(row["counted_for_grading"] for row in summary["comparison"]["seed_differences"])
    for name in OUTPUT_FILES:
        assert (output_dir / name).is_file(), name


def test_tampered_accuracy_is_rejected_even_when_summary_is_changed_with_it(
    workspace_tmp: Path,
) -> None:
    root = _copy_minimal_repo(workspace_tmp)
    run_dir = root / c.ARCHIVE_DIR / "runs" / "tabm-seed-0"
    report = load_json(run_dir / "report.json")
    summary = load_json(run_dir / "summary.json")
    report["metrics"]["test"]["accuracy"] += 0.01
    summary["scores"]["test"] += 0.01
    report_path = run_dir / "report.json"
    summary_path = run_dir / "summary.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    result = run_analysis(root=root, output_dir=workspace_tmp / "analysis")

    assert result["evidence_validity"]["all_valid"] is False
    assert result["grading"]["grade"] == "insufficient_evidence"
    tampered = next(run for run in result["runs"] if run["run_key"] == "tabm-seed-0")
    assert tampered["status"] == "invalid"
    assert tampered["issues"]


@pytest.mark.skipif(
    not (LABELS_DIR / "Y_train.npy").is_file()
    or not (LABELS_DIR / "Y_val.npy").is_file()
    or not (LABELS_DIR / "Y_test.npy").is_file(),
    reason="local frozen Wine labels are not available",
)
def test_test_confusion_matrices_recompute_reported_accuracy(workspace_tmp: Path) -> None:
    summary = run_analysis(root=REPO_ROOT, output_dir=workspace_tmp / "analysis")

    assert summary["confusion_matrices"]["labels_used"] is True
    assert len(summary["confusion_matrices"]["rows"]) == 6
    truth = np.load(LABELS_DIR / "Y_test.npy")
    assert truth.shape == (c.SPLIT_SIZES["test"],)
    for run in summary["runs"]:
        matrix = run["test_confusion_matrix"]
        assert matrix is not None
        values = np.asarray(matrix["matrix_true_rows_pred_cols"])
        assert values.shape == (2, 2)
        assert int(values.sum()) == c.SPLIT_SIZES["test"]
        assert int(values[0].sum()) == c.SPLIT_CLASS_COUNTS["test"][0]
        assert int(values[1].sum()) == c.SPLIT_CLASS_COUNTS["test"][1]
        assert matrix["correct"] == int(values[0][0] + values[1][1])
        assert matrix["recomputed_accuracy_decimal"] == pytest.approx(
            matrix["correct"] / c.SPLIT_SIZES["test"]
        )
        assert matrix["recomputed_accuracy_decimal"] == pytest.approx(
            run["test_accuracy_decimal"], abs=1e-12
        )
        assert matrix["abs_difference"] == 0.0
        assert matrix["rule"] == c.PROBABILITY_RULE
        assert matrix["exact_half_ties"]["count"] == 0
    assert summary["runs"][0]["test_confusion_matrix"]["matrix_true_rows_pred_cols"] == [
        [205, 67],
        [44, 221],
    ]


def test_analysis_refuses_to_write_into_formal_archive() -> None:
    with pytest.raises(ValueError, match="refusing to write"):
        run_analysis(root=REPO_ROOT, output_dir=REPO_ROOT / c.ARCHIVE_DIR)
    with pytest.raises(ValueError, match="refusing to write"):
        run_analysis(root=REPO_ROOT, output_dir=REPO_ROOT)


def test_explicit_labels_dir_must_contain_frozen_files(workspace_tmp: Path) -> None:
    empty = workspace_tmp / "empty-labels"
    empty.mkdir()

    with pytest.raises(ValueError, match="missing required files"):
        run_analysis(root=REPO_ROOT, labels_dir=empty, output_dir=workspace_tmp / "out")
    with pytest.raises(ValueError, match="labels directory not found"):
        run_analysis(
            root=REPO_ROOT,
            labels_dir=workspace_tmp / "does-not-exist",
            output_dir=workspace_tmp / "out",
        )


def test_analysis_without_labels_still_grades_from_archived_reports(
    workspace_tmp: Path,
) -> None:
    root = _copy_minimal_repo(workspace_tmp)

    summary: dict[str, Any] = run_analysis(root=root, output_dir=workspace_tmp / "analysis")

    assert summary["evidence_validity"]["all_valid"] is True
    assert summary["evidence_validity"]["verification_mode"] == "archive-only"
    assert summary["confusion_matrices"]["labels_used"] is False
    assert summary["confusion_matrices"]["rows"] == []
    assert all(run["test_confusion_matrix"] is None for run in summary["runs"])
    assert all(run["correct_test"] is None for run in summary["runs"])
    assert summary["grading"]["grade"] == "supported"
