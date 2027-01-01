"""Read-only verification of six fresh reruns against the archived formal evidence.

The rerun outputs are *not* the original formal evidence. They are the files
written by the fixed-entry ``run`` command in the existing local environment:
wrapper records and raw logs under the ignored ``.work`` tree and official
entry outputs under the ignored ``third_party/.../exp`` tree. This module
checks those files against the frozen inputs and protocol, then compares each
run with the archived formal result in ``results/formal``. It never trains,
never writes to either evidence tree, and does not re-grade the analysis.
"""

from __future__ import annotations

import datetime as dt
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from . import constants as c
from .checks import CheckLog
from .integrity import is_finite_number, load_json, parse_timer, sha256_file
from .metrics import recompute_split
from .provenance import check_provenance
from .runner import DEFAULT_FORMAL_OUTPUT_ROOT, DEFAULT_FORMAL_RECORDS_ROOT
from .verify import (
    PERF_ROUNDING_TOLERANCE_SECONDS,
    WALL_DATETIME_TOLERANCE_SECONDS,
    verify_archive,
)

VERIFY_RERUN_TOOL = "dataforge verify-rerun"
VERIFY_RERUN_VERSION = 1
VERIFY_RERUN_KIND = "dataforge.rerun-verification"
VERIFY_RERUN_RECORD = "results/repro/verification.json"
RERUN_EXPERIMENT = "dataforge-repro-v1"
RERUN_RECORDS_ROOT = DEFAULT_FORMAL_RECORDS_ROOT
RERUN_OUTPUT_ROOT = DEFAULT_FORMAL_OUTPUT_ROOT
REQUIRED_OUTPUT_FILES = ("report.json", "summary.json", "predictions.npz", "DONE")
LABEL_SPLITS = ("train", "val", "test")
METRIC_FIELDS = ("score", "accuracy", "cross-entropy", "roc-auc")


def _resolve(repo: Path, value: str | Path | None, default: str) -> Path:
    path = Path(default if value is None else value)
    return path.resolve() if path.is_absolute() else (repo / path).resolve()


def _display(path: Path, repo: Path) -> str:
    """Repository-relative POSIX path, or a non-absolute external placeholder."""

    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return f"<external>/{path.name}"


def _record_display(path: Path, repo: Path) -> str:
    """Mirror ``runner._display`` for pointers the wrapper wrote into record.json."""

    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return path.name


def _check_labels(repo: Path, log: CheckLog) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Load local frozen labels when present; absence only skips recomputation."""

    labels_dir = repo / c.PAPER_DIR / "data" / c.DATASET_NAME
    if not labels_dir.exists():
        return None, {
            "recomputed_from_predictions": False,
            "directory": None,
            "note": (
                "local frozen labels are absent; label-based np.round recomputation was skipped "
                "(all other checks and the archive comparison still ran)"
            ),
        }
    loaded: dict[str, np.ndarray] = {}
    ok = True
    for split in LABEL_SPLITS:
        name = f"Y_{split}.npy"
        path = labels_dir / name
        spec = c.DATASET_FILES[name]
        exists = path.is_file()
        matches = (
            exists and path.stat().st_size == spec["bytes"] and sha256_file(path) == spec["sha256"]
        )
        log.add(
            f"labels.{split}.frozen_file",
            matches,
            f"{name} is missing or does not match the frozen size/SHA-256",
        )
        ok = ok and matches
        if not exists:
            continue
        try:
            truth = np.load(path, allow_pickle=False)
            counts = (int(np.count_nonzero(truth == 0)), int(np.count_nonzero(truth == 1)))
            valid = (
                truth.shape == (c.SPLIT_SIZES[split],)
                and counts == c.SPLIT_CLASS_COUNTS[split]
                and bool(np.isin(truth, [0, 1]).all())
            )
            log.add(
                f"labels.{split}.shape_and_counts",
                valid,
                f"shape={truth.shape} counts={counts}",
            )
            ok = ok and valid
            if valid:
                loaded[split] = truth
        except Exception as error:  # noqa: BLE001 - reported as a failed check
            log.add(f"labels.{split}.load", False, f"{type(error).__name__}: {error}")
            ok = False
    performed = ok and len(loaded) == len(LABEL_SPLITS)
    return (loaded if performed else None), {
        "recomputed_from_predictions": performed,
        "directory": _display(labels_dir, repo),
        "note": (
            "local frozen labels loaded; rerun predictions were converted with the official "
            "np.round rule and checked against the rerun report"
            if performed
            else "local labels directory is present but failed its frozen checks; "
            "label-based recomputation was not used"
        ),
    }


def _config_matches_protocol(cfg: dict[str, Any], method: str, seed: int) -> bool:
    protocol_fields = (
        cfg.get("n_epochs") == -1
        and cfg.get("seed") == seed
        and cfg.get("batch_size") == 32
        and cfg.get("patience") == 16
        and cfg.get("amp") is True
        and cfg.get("gradient_clipping_norm") == 1.0
        and cfg.get("data", {}).get("cache") is True
        and cfg.get("data", {}).get("path") == f"data/{c.DATASET_NAME}"
        and cfg.get("data", {}).get("num_policy") == "noisy-quantile"
        and cfg.get("optimizer", {}).get("type") == "AdamW"
    )
    model = cfg.get("model", {})
    backbone = model.get("backbone", {})
    if method == "mlp":
        model_fields = (
            set(model) == {"arch_type", "backbone"}
            and model.get("arch_type") == "plain"
            and backbone == {"type": "MLP", "n_blocks": 2, "d_block": 432, "dropout": 0.0}
        )
    else:
        model_fields = (
            set(model) == {"arch_type", "k", "share_training_batches", "backbone"}
            and model.get("arch_type") == "tabm"
            and model.get("k") == 32
            and model.get("share_training_batches") is False
            and backbone == {"type": "MLP", "n_blocks": 4, "d_block": 480, "dropout": 0.0}
        )
    return protocol_fields and model_fields


def _differing_keys(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    keys = sorted(set(left) | set(right))
    return [key for key in keys if key != "time" and left.get(key) != right.get(key)]


def _bitwise_equal(left: np.ndarray, right: np.ndarray) -> bool:
    return (
        left.shape == right.shape
        and left.dtype == right.dtype
        and left.tobytes() == right.tobytes()
    )


def _verify_run(
    repo: Path,
    records: Path,
    outputs: Path,
    key: str,
    index: int,
    labels: dict[str, np.ndarray] | None,
    log: CheckLog,
) -> dict[str, Any]:
    method = key.split("-seed-")[0]
    seed = int(key.rsplit("-", 1)[1])
    expected_config = c.FORMAL_CONFIG_SHA256[key]

    # ---------- wrapper record ------------------------------------------
    record_path = records / key / "record.json"
    record_exists = record_path.is_file()
    log.add(
        "record.file_exists",
        record_exists,
        f"missing rerun record: {_display(record_path, repo)}",
    )
    if not record_exists:
        raise FileNotFoundError("missing rerun record.json")
    record = load_json(record_path)

    stdout_path = records / key / "stdout.log"
    stderr_path = records / key / "stderr.log"
    for name, path in (("stdout.log", stdout_path), ("stderr.log", stderr_path)):
        log.add(
            f"logs.{name}.exists",
            path.is_file(),
            f"missing rerun log: {_display(path, repo)}",
        )
    if not stdout_path.is_file() or not stderr_path.is_file():
        raise FileNotFoundError("missing rerun stdout/stderr log")
    stdout_text = stdout_path.read_text(encoding="utf-8")
    stderr_text = stderr_path.read_text(encoding="utf-8")

    run_dir = outputs / method / f"seed-{seed}-evaluation" / "0"
    expected_output_rel = _record_display(run_dir, repo)
    expected_command = [
        ".venv/Scripts/python.exe",
        "bin/model.py",
        f"configs/{key}.toml",
        "--output",
        expected_output_rel,
    ]

    log.add(
        "record.version_and_profile",
        record.get("record_version") == 1
        and record.get("profile") == "formal"
        and record.get("nonformal") is False,
        "record is not a version-1 formal wrapper record (nonformal must be false)",
    )
    log.add(
        "record.identity_and_order",
        record.get("run_key") == key
        and record.get("method") == method
        and record.get("seed") == seed
        and record.get("run_index") == index
        and record.get("order") == list(c.RUN_KEYS),
        "record identity, run_index or protocol order is inconsistent",
    )
    log.add(
        "record.order_required_completed",
        record.get("order_required_completed") == list(c.RUN_KEYS[:index]),
        f"order_required_completed={record.get('order_required_completed')}",
    )
    log.add(
        "record.exit_code_zero",
        record.get("exit_code") == 0,
        f"exit_code={record.get('exit_code')}",
    )
    log.add(
        "record.cwd_and_interpreter",
        record.get("cwd") == c.PAPER_DIR
        and record.get("python_executable") == ".venv/Scripts/python.exe",
        f"cwd={record.get('cwd')} interpreter={record.get('python_executable')}",
    )
    log.add(
        "record.command",
        record.get("command") == expected_command
        and record.get("command_line") == subprocess.list2cmdline(expected_command),
        "recorded command does not launch the frozen official entry with the fixed config",
    )
    log.add(
        "record.env_overrides",
        record.get("env_overrides") == {"PYTHONUTF8": "1"},
        "expected exactly PYTHONUTF8=1 as the environment override",
    )
    record_config = record.get("config", {})
    log.add(
        "record.config_frozen",
        record_config.get("path") == f"configs/{key}.toml"
        and record_config.get("sha256") == expected_config
        and record_config.get("kind") == "official-formal"
        and record_config.get("official_sha256") == expected_config,
        "record config path/hash/kind does not point at the frozen official config",
    )
    log.add(
        "record.source_hashes",
        record.get("upstream_commit") == c.UPSTREAM_COMMIT
        and record.get("model_py_sha256") == c.EXPECTED_MODEL_SHA256
        and record.get("timer") == c.WALL_TIMER_DESCRIPTION,
        "record upstream commit, model.py digest or timer description is inconsistent",
    )
    log.add(
        "record.output_dir",
        record.get("output_dir") == expected_output_rel,
        f"record output_dir={record.get('output_dir')} expected={expected_output_rel}",
    )
    log.add(
        "record.log_paths",
        record.get("stdout_path") == _record_display(stdout_path, repo)
        and record.get("stderr_path") == _record_display(stderr_path, repo),
        "record stdout/stderr pointers do not match the files read by this verification",
    )
    post = record.get("post_exit_observation", {})
    log.add(
        "record.post_exit_observation",
        post.get("DONE_exists") is True
        and post.get("report_json_exists") is True
        and post.get("stdout_bytes") == stdout_path.stat().st_size
        and post.get("stderr_bytes") == stderr_path.stat().st_size
        and post.get("stdout_sha256") == sha256_file(stdout_path)
        and post.get("stderr_sha256") == sha256_file(stderr_path),
        "post-exit observation does not match the rerun stdout/stderr files",
    )

    # ---------- wrapper timing (internal consistency only) --------------
    wall = record.get("wall_clock_seconds")
    perf_start = record.get("wall_clock_perf_start")
    perf_end = record.get("wall_clock_perf_end")
    log.add(
        "timing.wall_clock_positive_finite",
        is_finite_number(wall) and wall > 0,
        f"wall_clock_seconds={wall}",
    )
    log.add(
        "timing.perf_interval_matches_wall_clock",
        is_finite_number(perf_start)
        and is_finite_number(perf_end)
        and perf_end > perf_start
        and abs((perf_end - perf_start) - wall) <= PERF_ROUNDING_TOLERANCE_SECONDS,
        f"perf_start={perf_start} perf_end={perf_end} wall={wall}",
    )
    try:
        wall_start = dt.datetime.fromisoformat(record["wall_start"])
        wall_end = dt.datetime.fromisoformat(record["wall_end"])
        datetimes_ok = wall_start < wall_end
        interval = (wall_end - wall_start).total_seconds()
        interval_ok = abs(interval - wall) <= WALL_DATETIME_TOLERANCE_SECONDS
    except (KeyError, TypeError, ValueError):
        datetimes_ok = False
        interval_ok = False
        interval = float("nan")
    log.add(
        "timing.wall_datetimes_ordered",
        datetimes_ok,
        "wall_start/wall_end are missing, malformed or not increasing",
    )
    log.add(
        "timing.wall_interval_matches_wall_clock",
        interval_ok,
        f"wall datetime interval={interval} wall_clock_seconds={wall}",
    )

    # ---------- frozen config and protocol ------------------------------
    config_path = repo / "configs" / f"{key}.toml"
    config_exists = config_path.is_file()
    log.add(
        "config.file_exists",
        config_exists,
        f"missing frozen config: configs/{key}.toml",
    )
    if not config_exists:
        raise FileNotFoundError(f"missing frozen config: configs/{key}.toml")
    config_sha = sha256_file(config_path)
    log.add(
        "config.frozen_digest",
        config_sha == expected_config
        and record_config.get("sha256") == config_sha
        and record_config.get("official_sha256") == config_sha,
        "configs/<key>.toml or the recorded config digest does not match the frozen value",
    )
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    log.add(
        "config.protocol_fields",
        _config_matches_protocol(cfg, method, seed),
        "frozen config no longer carries the original protocol/model fields for this method/seed",
    )

    # ---------- raw logs written by the wrapper -------------------------
    try:
        paper_rel = (
            run_dir.resolve()
            .relative_to((repo / c.PAPER_DIR).resolve())
            .as_posix()
            .replace("/", "\\")
        )
    except ValueError:
        paper_rel = None
    log.add(
        "log.official_banners",
        paper_rel is not None
        and f"[>>>] {paper_rel} |" in stdout_text
        and f"[<<<] {paper_rel} |" in stdout_text,
        "official start/finish banners for the rerun output are missing from stdout.log",
    )
    log.add(
        "log.created_output",
        "Creating the output" in stderr_text,
        "stderr.log lacks the official 'Creating the output' line",
    )
    log.add(
        "log.cached_dataset",
        f"Using cached dataset: {c.CACHE_NAME}" in stderr_text,
        "stderr.log does not reference the frozen dataset cache",
    )
    log.add(
        "log.amp_enabled",
        "AMP enabled: True" in stderr_text,
        "stderr.log lacks 'AMP enabled: True'",
    )
    traceback_marker = "Traceback (most recent call last)"
    log.add(
        "log.no_traceback",
        traceback_marker not in stdout_text and traceback_marker not in stderr_text,
        "a Python traceback appears in the rerun logs",
    )

    # ---------- official rerun artifacts --------------------------------
    log.add(
        "output.dir_exists",
        run_dir.is_dir(),
        f"missing rerun output directory: {_display(run_dir, repo)}",
    )
    for name in REQUIRED_OUTPUT_FILES:
        log.add(
            f"files.{name}.exists",
            (run_dir / name).is_file(),
            f"missing rerun artifact: {_display(run_dir / name, repo)}",
        )
    missing = [name for name in REQUIRED_OUTPUT_FILES if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError("missing rerun artifacts: " + ", ".join(missing))

    report = load_json(run_dir / "report.json")
    summary = load_json(run_dir / "summary.json")
    log.add(
        "report.config_equals_frozen_toml",
        report.get("config") == cfg,
        "rerun report.config differs from the frozen configs/<key>.toml",
    )
    log.add(
        "report.function_and_prediction_type",
        report.get("function") == c.OFFICIAL_FUNCTION and report.get("prediction_type") == "probs",
        "rerun report.function or prediction_type is not the official entry value",
    )
    log.add(
        "report.gpus",
        report.get("gpus") == [c.RECORDED_GPU] and summary.get("gpus") == report.get("gpus"),
        f"gpus={report.get('gpus')} summary.gpus={summary.get('gpus')}",
    )
    log.add(
        "report.epoch_size",
        report.get("epoch_size") == c.EXPECTED_EPOCH_SIZE,
        f"epoch_size={report.get('epoch_size')}",
    )
    n_parameters = report.get("n_parameters")
    log.add(
        "report.n_parameters",
        isinstance(n_parameters, int)
        and not isinstance(n_parameters, bool)
        and n_parameters == c.EXPECTED_N_PARAMETERS[method]
        and summary.get("n_parameters") == n_parameters,
        f"n_parameters={n_parameters} summary.n_parameters={summary.get('n_parameters')}",
    )
    best_step = report.get("best_step")
    epoch_size = report.get("epoch_size")
    log.add(
        "report.best_step",
        isinstance(best_step, int)
        and not isinstance(best_step, bool)
        and isinstance(epoch_size, int)
        and epoch_size > 0
        and best_step > 0
        and best_step % epoch_size == 0,
        f"best_step={best_step} epoch_size={epoch_size}",
    )
    scores = {
        split: report.get("metrics", {}).get(split, {}).get("score") for split in LABEL_SPLITS
    }
    log.add(
        "summary.scores_equal_report",
        summary.get("scores") == scores and summary.get("function") == report.get("function"),
        "summary scores/function differ from the rerun report",
    )
    log.add(
        "summary.time_equals_report",
        summary.get("time") == report.get("time") and _timer_positive(report.get("time")),
        "summary.time differs from report.time or is not a positive official timer",
    )
    for split, size in c.SPLIT_SIZES.items():
        metrics = report.get("metrics", {}).get(split, {})
        finite = all(is_finite_number(metrics.get(name)) for name in METRIC_FIELDS)
        support = metrics.get("weighted avg", {}).get("support")
        log.add(
            f"metrics.{split}",
            finite and support == float(size) and metrics.get("accuracy") == metrics.get("score"),
            f"split={split} finite={finite} support={support}",
        )

    with np.load(run_dir / "predictions.npz", allow_pickle=False) as prediction_file:
        log.add(
            "predictions.keys",
            set(prediction_file.files) == set(c.SPLIT_SIZES),
            f"prediction keys: {sorted(prediction_file.files)}",
        )
        arrays = {split: prediction_file[split] for split in c.SPLIT_SIZES}
    for split, size in c.SPLIT_SIZES.items():
        values = arrays[split]
        log.add(
            f"predictions.{split}.shape_dtype_range",
            values.shape == (size,)
            and str(values.dtype) == "float32"
            and bool(np.isfinite(values).all())
            and bool((values >= 0).all() and (values <= 1).all()),
            f"shape={values.shape} dtype={values.dtype}",
        )

    local_labels: dict[str, Any] = {"performed": labels is not None}
    if labels is not None:
        recomputed_values: dict[str, float] = {}
        for split in c.SPLIT_SIZES:
            fresh = recompute_split(labels[split], arrays[split])
            recomputed_values[split] = fresh["recomputed"]
            reported = report["metrics"][split]["score"]
            log.add(
                f"labels.{split}.np_round_accuracy_equals_report",
                abs(fresh["recomputed"] - reported) < 1e-12
                and report["metrics"][split]["accuracy"] == reported,
                f"np.round accuracy={fresh['recomputed']} report={reported}",
            )
        local_labels["recomputed_accuracy_decimal"] = recomputed_values
        local_labels["equals_report"] = all(
            abs(recomputed_values[split] - report["metrics"][split]["score"]) < 1e-12
            for split in c.SPLIT_SIZES
        )

    # ---------- comparison with the archived formal result ---------------
    archived_dir = repo / c.ARCHIVE_DIR / "runs" / key
    archived_report = load_json(archived_dir / "report.json")
    archived_summary = load_json(archived_dir / "summary.json")
    archived_record = load_json(archived_dir / "record.json")
    with np.load(archived_dir / "predictions.npz", allow_pickle=False) as archived_file:
        archived_arrays = {split: archived_file[split] for split in c.SPLIT_SIZES}

    rerun_accuracy = report.get("metrics", {}).get("test", {}).get("accuracy")
    archived_accuracy = archived_report.get("metrics", {}).get("test", {}).get("accuracy")
    accuracy_comparable = is_finite_number(rerun_accuracy) and is_finite_number(archived_accuracy)
    accuracy_equal = bool(accuracy_comparable and rerun_accuracy == archived_accuracy)
    test_accuracy: dict[str, Any] = {
        "rerun_decimal": rerun_accuracy if accuracy_comparable else None,
        "archived_decimal": archived_accuracy if accuracy_comparable else None,
        "rerun_percent": rerun_accuracy * 100.0 if accuracy_comparable else None,
        "archived_percent": archived_accuracy * 100.0 if accuracy_comparable else None,
        "difference_decimal": (rerun_accuracy - archived_accuracy if accuracy_comparable else None),
        "difference_pp": (rerun_accuracy - archived_accuracy) * 100.0
        if accuracy_comparable
        else None,
        "equal": accuracy_equal,
    }
    rerun_parameters = report.get("n_parameters")
    archived_parameters = archived_report.get("n_parameters")
    parameters_comparable = (
        isinstance(rerun_parameters, int)
        and not isinstance(rerun_parameters, bool)
        and isinstance(archived_parameters, int)
        and not isinstance(archived_parameters, bool)
    )
    parameters_equal = bool(parameters_comparable and rerun_parameters == archived_parameters)
    n_parameters_comparison = {
        "rerun": rerun_parameters if parameters_comparable else None,
        "archived": archived_parameters if parameters_comparable else None,
        "difference": (rerun_parameters - archived_parameters if parameters_comparable else None),
        "equal": parameters_equal,
    }

    report_diff_keys = _differing_keys(report, archived_report)
    summary_diff_keys = _differing_keys(summary, archived_summary)
    metrics_comparison: dict[str, Any] = {}
    for split in LABEL_SPLITS:
        rerun_metrics = report.get("metrics", {}).get(split, {})
        archived_metrics = archived_report.get("metrics", {}).get(split, {})
        metrics_comparison[split] = {
            "rerun": {name: rerun_metrics.get(name) for name in METRIC_FIELDS},
            "archived": {name: archived_metrics.get(name) for name in METRIC_FIELDS},
            "equal": rerun_metrics == archived_metrics,
        }
    predictions_comparison: dict[str, Any] = {}
    for split in c.SPLIT_SIZES:
        rerun_values = arrays[split]
        archived_values = archived_arrays[split]
        same_shape = rerun_values.shape == archived_values.shape
        max_abs = (
            float(
                np.max(np.abs(rerun_values.astype(np.float64) - archived_values.astype(np.float64)))
            )
            if same_shape and rerun_values.size
            else None
        )
        predictions_comparison[split] = {
            "bitwise_equal": _bitwise_equal(rerun_values, archived_values),
            "max_abs_difference": max_abs,
            "rerun_shape": list(rerun_values.shape),
            "rerun_dtype": str(rerun_values.dtype),
            "archived_shape": list(archived_values.shape),
            "archived_dtype": str(archived_values.dtype),
        }

    differing_fields: list[str] = []
    if not accuracy_equal:
        differing_fields.append("test_accuracy")
    if not parameters_equal:
        differing_fields.append("n_parameters")
    differing_fields.extend(f"report.{name}" for name in report_diff_keys)
    differing_fields.extend(f"summary.{name}" for name in summary_diff_keys)
    for split, item in predictions_comparison.items():
        if not item["bitwise_equal"]:
            differing_fields.append(f"predictions.{split}")

    comparison: dict[str, Any] = {
        "status": "different" if differing_fields else "identical",
        "test_accuracy": test_accuracy,
        "n_parameters": n_parameters_comparison,
        "metrics": metrics_comparison,
        "report_fields_excluding_time": {
            "equal": not report_diff_keys,
            "differing": report_diff_keys,
        },
        "summary_fields_excluding_time": {
            "equal": not summary_diff_keys,
            "differing": summary_diff_keys,
        },
        "predictions": {
            "splits": predictions_comparison,
            "all_splits_bitwise_equal": all(
                item["bitwise_equal"] for item in predictions_comparison.values()
            ),
            "file_bytes_identical": sha256_file(run_dir / "predictions.npz")
            == sha256_file(archived_dir / "predictions.npz"),
        },
        "differing_fields": differing_fields,
        "rule": (
            "exact equality, no tolerance: test accuracy (decimal and percentage points), "
            "n_parameters, every report/summary top-level field except time, and each "
            "prediction array bit-for-bit"
        ),
    }

    archived_wall = archived_record.get("wall_clock_seconds")
    timing: dict[str, Any] = {
        "wall_clock_seconds": wall,
        "archived_wall_clock_seconds": archived_wall,
        "difference_seconds": (
            round(wall - archived_wall, 6)
            if is_finite_number(wall) and is_finite_number(archived_wall)
            else None
        ),
        "official_report_time": {
            "rerun": report.get("time"),
            "archived": archived_report.get("time"),
            "role": "secondary observation only, never end-to-end timing",
        },
        "note": "observation only; not compared for equality and never decides the verdict",
    }
    return {
        "comparison": comparison,
        "timing": timing,
        "local_labels_recompute": local_labels,
    }


def _timer_positive(value: Any) -> bool:
    try:
        return parse_timer(value) > 0
    except (TypeError, ValueError):
        return False


def verify_rerun(
    root: Path | str = c.REPO_ROOT,
    records_root: Path | str | None = None,
    output_root: Path | str | None = None,
) -> dict[str, Any]:
    """Verify the six reruns in the local workspace without modifying any evidence."""

    repo = Path(root).resolve()
    records = _resolve(repo, records_root, RERUN_RECORDS_ROOT)
    outputs = _resolve(repo, output_root, RERUN_OUTPUT_ROOT)

    global_log = CheckLog()
    try:
        provenance = check_provenance(repo)
        provenance_valid = bool(provenance["all_valid"])
        provenance_failed = list(provenance["checks_failed"])
    except Exception as error:  # noqa: BLE001 - reported as a failed check
        provenance_valid = False
        provenance_failed = [f"{type(error).__name__}: {error}"]
    global_log.add(
        "provenance.frozen_inputs",
        provenance_valid,
        "frozen input provenance failed: " + ", ".join(provenance_failed),
    )
    try:
        archive_report = verify_archive(repo)
        archive_valid = archive_report.get("all_six_valid") is True
        archive_failed = list(archive_report.get("archive_checks_failed", []))
        archive_detail = "archived formal reference failed verification: " + (
            ", ".join(archive_failed) or "not all six archived runs are valid"
        )
    except Exception as error:  # noqa: BLE001 - reported as a failed check
        archive_valid = False
        archive_detail = (
            f"archived formal reference could not be verified: {type(error).__name__}: {error}"
        )
    global_log.add("archive.reference_valid", archive_valid, archive_detail)
    global_log.add(
        "records.root_exists",
        records.is_dir(),
        f"missing rerun records root: {_display(records, repo)}",
    )
    global_log.add(
        "outputs.root_exists",
        outputs.is_dir(),
        f"missing rerun output root: {_display(outputs, repo)}",
    )
    present_dirs = (
        sorted(path.name for path in records.iterdir() if path.is_dir()) if records.is_dir() else []
    )
    global_log.add(
        "records.run_set_exact",
        present_dirs == sorted(c.RUN_KEYS),
        f"record directories are {present_dirs}; expected exactly the six frozen run keys",
    )
    labels, labels_info = _check_labels(repo, global_log)

    results: list[dict[str, Any]] = []
    for index, key in enumerate(c.RUN_KEYS):
        method, seed = c.FORMAL_ORDER[index]
        log = CheckLog()
        extras: dict[str, Any] = {
            "comparison": {"status": "not_comparable", "differing_fields": []},
            "timing": None,
            "local_labels_recompute": {"performed": labels is not None},
        }
        try:
            extras = _verify_run(repo, records, outputs, key, index, labels, log)
        except Exception as error:  # noqa: BLE001 - reported as a failed check
            log.add("run.exception", False, f"{type(error).__name__}: {error}")
        status = "valid" if global_log.all_passed and log.all_passed else "invalid"
        comparison = extras["comparison"]
        if status == "invalid" and comparison.get("status") == "identical":
            comparison["status"] = "not_comparable"
        results.append(
            {
                "key": key,
                "method": method,
                "seed": seed,
                "status": status,
                "checks_total": log.total,
                "checks_passed": log.total - len(log.failed_names),
                "checks_failed": log.failed_names,
                "failures": log.failures,
                "comparison": comparison,
                "timing": extras.get("timing"),
                "local_labels_recompute": extras.get("local_labels_recompute"),
            }
        )

    valid = sum(1 for result in results if result["status"] == "valid")
    all_valid = (
        global_log.all_passed and len(results) == len(c.RUN_KEYS) and valid == len(c.RUN_KEYS)
    )
    differing_runs = [
        result["key"] for result in results if result["comparison"].get("status") == "different"
    ]
    if not all_valid:
        verdict_code, verdict_zh, exit_code = "invalid", "核验未通过", 1
    elif differing_runs:
        verdict_code, verdict_zh, exit_code = "different", "有差异", 1
    else:
        verdict_code, verdict_zh, exit_code = "consistent", "一致", 0

    manifest_path = repo / c.ARCHIVE_MANIFEST
    timing_observation = {
        "wall_clock_seconds": {
            result["key"]: {
                "rerun": result["timing"]["wall_clock_seconds"],
                "archived": result["timing"]["archived_wall_clock_seconds"],
                "difference": result["timing"]["difference_seconds"],
            }
            for result in results
            if result.get("timing") is not None
        },
        "official_report_time": {
            result["key"]: result["timing"]["official_report_time"]
            for result in results
            if result.get("timing") is not None
        },
        "rule": (
            "Wall-clock values and the official internal timer are observations only. They are "
            "never compared for equality and never decide the verdict. End-to-end timing is the "
            "wrapper's record.wall_clock_seconds (perf_counter around Popen...wait), not the "
            "official report.time."
        ),
    }
    return {
        "tool": VERIFY_RERUN_TOOL,
        "kind": VERIFY_RERUN_KIND,
        "verification_version": VERIFY_RERUN_VERSION,
        "scope": {
            "purpose": (
                "read-only verification of six reruns launched in the existing local environment "
                "against the archived formal results"
            ),
            "is_original_formal_evidence": False,
            "is_rerun_review_only": True,
            "rewrites_grading": False,
            "reference": c.ARCHIVE_DIR,
        },
        "inputs": {
            "records_root": _display(records, repo),
            "output_root": _display(outputs, repo),
            "archive_reference": c.ARCHIVE_DIR,
            "archive_manifest": {
                "path": c.ARCHIVE_MANIFEST,
                "sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
            },
        },
        "labels": labels_info,
        "global_checks_total": global_log.total,
        "global_checks_passed": global_log.total - len(global_log.failed_names),
        "global_checks_failed": global_log.failed_names,
        "global_failures": global_log.failures,
        "runs_checked": len(results),
        "valid_runs": valid,
        "all_six_valid": all_valid,
        "all_comparisons_identical": all(
            result["comparison"].get("status") == "identical" for result in results
        ),
        "runs": results,
        "differing_runs": differing_runs,
        "timing_observation": timing_observation,
        "verdict": verdict_zh,
        "verdict_code": verdict_code,
        "exit_code": exit_code,
        "verdict_rule": (
            "exit 0 (consistent) only when all six reruns are technically valid and every "
            "compared field is exactly equal to the archived formal result; any invalid run or "
            "any numeric/array difference yields exit 1. No tolerance is applied."
        ),
    }
