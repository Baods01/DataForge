"""Command-line entry points for the DataForge reproducibility scaffold."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from . import __version__
from . import constants as c
from .analyze import run_analysis
from .archive import build_archive
from .data import DataPreparationError, prepare_dataset
from .integrity import write_json
from .provenance import check_provenance
from .rerun import verify_rerun
from .runner import launch, plan_run
from .verify import verify_archive


def _add_common_root(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root",
        type=Path,
        default=c.REPO_ROOT,
        help="repository root (default: the checkout containing this package)",
    )


def _print_failures(failed: list[str], failures: dict[str, str], indent: str = "    ") -> None:
    for name in failed:
        print(f"{indent}- {name}: {failures.get(name, 'check failed')}")


def _print_verification(report: dict[str, Any]) -> None:
    mode = report.get("mode", "archive-only")
    if "error" in report:
        print(f"Archive verification FAILED to start: {report['error']}")
        return
    print(
        f"Archive verification ({mode}): runs {report['valid_runs']}/{report['runs_checked']} "
        f"valid; archive checks {report['archive_checks_passed']}/"
        f"{report['archive_checks_total']}"
    )
    for result in report["runs"]:
        print(
            f"  {result['status'].upper():7} {result['key']} "
            f"checks={result['checks_passed']}/{result['checks_total']}"
        )
        _print_failures(result["checks_failed"], result["failures"])
    if report["archive_checks_failed"]:
        print("  archive-level failures:")
        _print_failures(report["archive_checks_failed"], report["archive_failures"])
    verdict = "PASS" if report["all_valid"] else "FAIL"
    suffix = " (all six valid)" if report["all_six_valid"] else ""
    print(f"RESULT: {verdict}{suffix}")


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        report = verify_archive(
            root=args.root,
            labels_dir=args.labels_dir,
            run_keys=args.run or None,
        )
    except ValueError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    if args.output is not None:
        write_json(args.output, report)
    _print_verification(report)
    return 0 if report["all_valid"] else 1


def _print_rerun_verification(report: dict[str, Any]) -> None:
    print(
        f"Rerun verification: runs {report['valid_runs']}/{report['runs_checked']} valid; "
        f"global checks {report['global_checks_passed']}/{report['global_checks_total']}"
    )
    if report["global_checks_failed"]:
        print("  global failures:")
        _print_failures(report["global_checks_failed"], report["global_failures"])
    for run in report["runs"]:
        comparison = run["comparison"]
        print(
            f"  {run['status'].upper():7} {run['key']} checks={run['checks_passed']}/"
            f"{run['checks_total']} comparison={comparison.get('status')}"
        )
        _print_failures(run["checks_failed"], run["failures"])
        accuracy = comparison.get("test_accuracy") or {}
        parameters = comparison.get("n_parameters") or {}
        if (
            accuracy.get("rerun_decimal") is not None
            and accuracy.get("archived_decimal") is not None
        ):
            print(
                f"          test accuracy rerun={accuracy['rerun_decimal']} "
                f"({accuracy['rerun_percent']:.6f} pp) archived={accuracy['archived_decimal']} "
                f"({accuracy['archived_percent']:.6f} pp) diff={accuracy['difference_pp']:+.6f} pp"
            )
            print(
                f"          n_parameters rerun={parameters.get('rerun')} "
                f"archived={parameters.get('archived')} diff={parameters.get('difference')}"
            )
        if comparison.get("differing_fields"):
            print("          differing fields: " + ", ".join(comparison["differing_fields"]))
    print("  wall clock (observation only, never a pass criterion):")
    for run in report["runs"]:
        timing = run.get("timing")
        if timing and timing.get("wall_clock_seconds") is not None:
            print(
                f"    {run['key']}: rerun={timing['wall_clock_seconds']} s "
                f"archived={timing.get('archived_wall_clock_seconds')} s"
            )
    verdict_lines = {
        "consistent": "CONSISTENT (all six valid; compared values identical to results/formal)",
        "different": "DIFFERENT (six runs valid but compared values differ from results/formal)",
        "invalid": "INVALID (rerun verification failed)",
    }
    print(f"RESULT: {verdict_lines[report['verdict_code']]}")


def _cmd_verify_rerun(args: argparse.Namespace) -> int:
    report = verify_rerun(
        root=args.root,
        records_root=args.records_root,
        output_root=args.output_root,
    )
    if args.output is not None:
        write_json(args.output, report)
    _print_rerun_verification(report)
    return int(report["exit_code"])


def _cmd_analyze(args: argparse.Namespace) -> int:
    try:
        summary = run_analysis(
            root=args.root,
            labels_dir=args.labels_dir,
            output_dir=args.output_dir,
        )
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    validity = summary["evidence_validity"]
    grading = summary["grading"]
    comparison = summary["comparison"]
    output_dir = (
        args.output_dir if args.output_dir is not None else Path(args.root) / "results" / "analysis"
    )
    print(
        f"Analysis written: {output_dir} ({len(summary['outputs'])} files); "
        f"evidence {validity['valid_runs']}/{validity['runs_checked']} valid "
        f"({validity['verification_mode']})"
    )
    for method in c.METHODS:
        block = summary["methods"][method]
        dec = block["test_accuracy"]["decimal"]
        pct = block["test_accuracy"]["percent"]
        label = "MLP" if method == "mlp" else "TabM"
        if dec["mean"] is None:
            print(f"  {label}: no valid runs")
            continue
        print(
            f"  {label}: test accuracy mean={dec['mean']:.6f} "
            f"({pct['mean']:.4f} pp), sample std={dec['sample_std']}, "
            f"range={dec['range']}"
        )
    D_value = comparison["D_pp"]
    print(
        f"  D={None if D_value is None else round(D_value, 4)} pp, W={comparison['W']}/3; "
        f"grade={grading['grade']} ({grading['grade_zh']})"
    )
    parameter_ratio = comparison["n_parameters"]["ratio_tabm_over_mlp"]
    wall_ratio = comparison["wall_clock"]["median_ratio_tabm_over_mlp"]
    print(
        "  cost (TabM/MLP): parameters "
        + ("n/a" if parameter_ratio is None else f"x{parameter_ratio['ratio']:.4f}")
        + ", median wall clock "
        + ("n/a" if wall_ratio is None else f"x{wall_ratio['ratio']:.4f}")
    )
    print(f"RESULT: {grading['grade_zh']}" + (" (evidence valid)" if validity["all_valid"] else ""))
    return 0 if validity["all_valid"] else 1


def _cmd_provenance(args: argparse.Namespace) -> int:
    report = check_provenance(args.root)
    print(
        f"Provenance check: {report['checks_total'] - len(report['checks_failed'])}/"
        f"{report['checks_total']} passed"
    )
    if report["checks_failed"]:
        _print_failures(report["checks_failed"], report["failures"], indent="  ")
        print("RESULT: FAIL")
        return 1
    print("RESULT: PASS (fixed upstream subset, official configs, smoke config and lock)")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        plan = plan_run(
            root=c.REPO_ROOT,
            method=args.method,
            seed=args.seed,
            smoke=args.smoke,
            config=args.config,
            output_root=args.output_root,
            records_root=args.records_root,
            python=args.python,
        )
        return launch(plan)
    except (ValueError, RuntimeError, FileExistsError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    try:
        result = prepare_dataset(args.archive)
    except DataPreparationError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    target: Path = result["target"]
    try:
        display = target.resolve().relative_to(c.REPO_ROOT).as_posix()
    except ValueError:
        display = target.name
    print(
        f"{result['status']}: {result['dataset']} -> {display} "
        f"({len(result['files'])} files, data.tar sha256={result['archive_sha256']})"
    )
    return 0


def _cmd_archive(args: argparse.Namespace) -> int:
    try:
        manifest = build_archive(
            repo_root=c.REPO_ROOT,
            site_root=args.site_root,
            output_root=args.output_root,
        )
    except (ValueError, FileExistsError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"Archive built: {len(manifest['runs'])} runs, "
        f"{len(manifest['auxiliary']['items'])} auxiliary head-selection items"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI parser (also used by tests)."""

    parser = argparse.ArgumentParser(
        prog="dataforge",
        description=("Read-only verification and fixed-entry runner for the TabM Wine comparison."),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify = subparsers.add_parser(
        "verify", help="read and verify the archived six-run formal evidence"
    )
    _add_common_root(verify)
    verify.add_argument(
        "--run",
        action="append",
        choices=c.RUN_KEYS,
        help="verify only this run (repeatable; default: all six)",
    )
    verify.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help=(
            "directory containing Y_train.npy/Y_val.npy/Y_test.npy; when given, "
            "accuracy is independently recomputed with the official np.round rule"
        ),
    )
    verify.add_argument(
        "--output", type=Path, default=None, help="also write the JSON verification report"
    )
    verify.set_defaults(func=_cmd_verify)

    rerun_verify = subparsers.add_parser(
        "verify-rerun",
        help="read-only: verify the six rerun outputs against the archived formal results",
    )
    _add_common_root(rerun_verify)
    rerun_verify.add_argument(
        "--records-root",
        type=Path,
        default=None,
        help=(
            "rerun records root written by the run command (default: .work/dataforge/runs/repro-v1)"
        ),
    )
    rerun_verify.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "rerun official output root written by the run command "
            "(default: third_party/tabm/paper/exp/dataforge-repro-v1)"
        ),
    )
    rerun_verify.add_argument(
        "--output", type=Path, default=None, help="also write the JSON rerun verification report"
    )
    rerun_verify.set_defaults(func=_cmd_verify_rerun)

    analyze = subparsers.add_parser(
        "analyze",
        help=(
            "read-only analysis of results/formal: summary tables, figures, efficiency cost "
            "and frozen grading written to results/analysis"
        ),
    )
    _add_common_root(analyze)
    analyze.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help=(
            "directory containing frozen Y_train/Y_val/Y_test.npy for label-based verification "
            "and test confusion matrices (default: use the local prepared dataset when present)"
        ),
    )
    analyze.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="analysis output directory (default: <root>/results/analysis)",
    )
    analyze.set_defaults(func=_cmd_analyze)

    provenance = subparsers.add_parser(
        "check-provenance", help="check frozen upstream files, configs and requirements.lock.txt"
    )
    _add_common_root(provenance)
    provenance.set_defaults(func=_cmd_provenance)

    run = subparsers.add_parser(
        "run", help="launch the unmodified official paper/bin/model.py once"
    )
    run.add_argument("--method", required=True, choices=c.METHODS)
    run.add_argument("--seed", required=True, type=int, choices=c.SEEDS)
    run.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "non-formal smoke: requires --config with positive n_epochs and keeps outputs in .work"
        ),
    )
    run.add_argument(
        "--config",
        default=None,
        help="config path; formal mode accepts only a byte-identical official formal config",
    )
    run.add_argument("--output-root", default=None, help="override the default ignored output root")
    run.add_argument("--records-root", default=None, help="override the .work records root")
    run.add_argument(
        "--python", default=None, help="training interpreter (default: .venv/Scripts/python.exe)"
    )
    run.set_defaults(func=_cmd_run)

    prepare = subparsers.add_parser(
        "prepare-data",
        help="verify data.tar and extract only classif-num-medium-0-wine under paper/data",
    )
    prepare.add_argument(
        "--archive", required=True, type=Path, help="path to the official data.tar"
    )
    prepare.set_defaults(func=_cmd_prepare_data)

    archive = subparsers.add_parser(
        "archive",
        help="maintainer: rebuild results/formal from the untouched .work formal site",
    )
    archive.add_argument("--site-root", default=None, help="working site root (default: .work)")
    archive.add_argument(
        "--output-root", default=None, help="new archive directory (default: results/formal)"
    )
    archive.set_defaults(func=_cmd_archive)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to the selected command."""

    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
