"""Read-only verification of the archived six-run formal evidence."""

from __future__ import annotations

import datetime as dt
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from . import constants as c
from .checks import CheckLog
from .integrity import (
    absolute_paths_in,
    file_record,
    is_finite_number,
    load_json,
    parse_timer,
    sha256_file,
)
from .metrics import recompute_split
from .provenance import lock_digests

WALL_DATETIME_TOLERANCE_SECONDS = 0.01
PERF_ROUNDING_TOLERANCE_SECONDS = 1e-5
EXPECTED_SITE_CHECKS = 97


def _check_global(root: Path, manifest: dict[str, Any], log: CheckLog) -> None:
    log.add(
        "archive.kind",
        manifest.get("manifest_version") == 1
        and manifest.get("kind") == "dataforge.formal-archive",
        "manifest is not a version-1 dataforge.formal-archive manifest",
    )
    upstream = manifest.get("upstream", {})
    log.add(
        "archive.upstream_identity",
        upstream.get("repository") == c.UPSTREAM_REPOSITORY
        and upstream.get("commit") == c.UPSTREAM_COMMIT
        and upstream.get("license") == c.UPSTREAM_LICENSE
        and upstream.get("archive_sha256") == c.UPSTREAM_ARCHIVE_SHA256
        and upstream.get("archive_bytes") == c.UPSTREAM_ARCHIVE_BYTES
        and upstream.get("model_py_sha256") == c.EXPECTED_MODEL_SHA256,
        "manifest upstream identity does not match the frozen constants",
    )
    log.add(
        "archive.order_and_run_list",
        manifest.get("order") == list(c.RUN_KEYS)
        and manifest.get("planned_runs") == 6
        and [run.get("key") for run in manifest.get("runs", [])] == list(c.RUN_KEYS),
        "manifest order or run list is not the frozen six-run order",
    )
    offenders = absolute_paths_in(manifest)
    log.add(
        "archive.paths_relative",
        not offenders,
        f"machine-absolute path strings found: {offenders[:3]}",
    )
    frozen = manifest.get("frozen", {})
    lock = frozen.get("requirements_lock", {})
    try:
        digests = lock_digests(root / c.LOCK_FILE)
    except OSError:
        digests = {}
    log.add(
        "archive.lock_matches_manifest",
        lock.get("path") == c.LOCK_FILE
        and lock.get("lines") == c.LOCK_LINES
        and lock.get("sha256_raw") == c.LOCK_SHA256_RAW == digests.get("sha256_raw")
        and lock.get("sha256_lf") == c.LOCK_SHA256_LF == digests.get("sha256_lf")
        and lock.get("bytes") == digests.get("bytes"),
        "requirements.lock.txt or its manifest record does not match the frozen lock",
    )
    dataset = frozen.get("dataset", {})
    source = dataset.get("source_archive", {})
    log.add(
        "archive.dataset_identity",
        dataset.get("name") == c.DATASET_NAME
        and source.get("filename") == "data.tar"
        and source.get("bytes") == c.DATA_ARCHIVE_BYTES
        and source.get("sha256") == c.DATA_ARCHIVE_SHA256
        and dataset.get("cache", {}).get("filename") == c.CACHE_NAME
        and dataset.get("cache", {}).get("bytes") == c.CACHE_BYTES
        and dataset.get("cache", {}).get("sha256") == c.CACHE_SHA256,
        "manifest dataset or cache identity does not match the frozen constants",
    )
    files = dataset.get("files", {})
    expected_files = {
        name: {"bytes": spec["bytes"], "sha256": spec["sha256"]}
        for name, spec in c.DATASET_FILES.items()
    }
    log.add(
        "archive.dataset_files",
        files == expected_files,
        "manifest dataset file list does not match the eight frozen files",
    )
    runtime = frozen.get("runtime", {})
    log.add(
        "archive.runtime_device",
        runtime.get("device_names") == [c.RECORDED_GPU],
        f"recorded device names: {runtime.get('device_names')}",
    )
    log.add(
        "archive.protocol_splits",
        manifest.get("protocol", {}).get("splits")
        == {
            split: {"rows": c.SPLIT_SIZES[split], "class_counts": list(counts)}
            for split, counts in c.SPLIT_CLASS_COUNTS.items()
        },
        "manifest protocol split sizes or class counts are not the frozen values",
    )
    auxiliary = manifest.get("auxiliary", {})
    items = auxiliary.get("items", [])
    expected_items = [
        (f"tabm-seed-{seed}", kind) for seed in c.SEEDS for kind in ("best-head", "greedy-heads")
    ]
    log.add(
        "archive.auxiliary_list",
        auxiliary.get("included_in_main_results") is False
        and [(item.get("run_key"), item.get("kind")) for item in items] == expected_items,
        "auxiliary head-selection list is incomplete or marked as a main result",
    )
    aux_ok = True
    for item in items:
        heads = item.get("heads")
        aux_ok = aux_ok and (
            item.get("archived") is False
            and isinstance(heads, list)
            and len(heads) >= 1
            and all(isinstance(head, int) and not isinstance(head, bool) for head in heads)
            and all(0 <= head < 32 for head in heads)
            and isinstance(item.get("report_sha256"), str)
            and len(item["report_sha256"]) == 64
        )
        try:
            aux_ok = aux_ok and parse_timer(item.get("head_selection_time", "")) > 0
        except (ValueError, TypeError):
            aux_ok = False
    log.add(
        "archive.auxiliary_heads_valid",
        aux_ok,
        "auxiliary head record is malformed",
    )


def _verify_run(
    root: Path,
    manifest: dict[str, Any],
    entry: dict[str, Any],
    index: int,
    log: CheckLog,
    labels_dir: Path | None,
) -> None:
    key = entry["key"]
    method = entry["method"]
    seed = entry["seed"]
    run_dir = root / c.ARCHIVE_DIR / "runs" / key
    log.add(
        "manifest.entry_identity",
        key == c.run_key(method, seed)
        and (method, seed) == c.FORMAL_ORDER[index]
        and entry.get("order_index") == index,
        "manifest entry identity or order index is inconsistent",
    )

    # ---------- frozen config -------------------------------------------
    config_entry = entry.get("config", {})
    expected_config = c.FORMAL_CONFIG_SHA256[key]
    config_path = root / "configs" / f"{key}.toml"
    config_record = file_record(config_path)
    config_bytes = config_path.read_bytes()
    log.add(
        "config.manifest_matches_file",
        config_entry.get("path") == f"configs/{key}.toml"
        and config_entry.get("sha256") == expected_config
        and config_entry.get("bytes") == config_record["bytes"]
        and config_record["sha256"] == expected_config
        and config_entry.get("upstream_path") == c.FORMAL_CONFIG_UPSTREAM_PATH[key],
        f"configs/{key}.toml does not match its frozen digest or manifest entry",
    )
    cfg = tomllib.loads(config_bytes.decode("utf-8"))

    # ---------- raw files and hashes ------------------------------------
    raw_spec = entry.get("raw_files", {})
    log.add(
        "manifest.raw_file_set",
        set(raw_spec) == set(c.RAW_ARTIFACT_NAMES),
        f"raw file set: {sorted(raw_spec)}",
    )
    for name in c.RAW_ARTIFACT_NAMES:
        path = run_dir / name
        exists = path.is_file()
        log.add(
            f"files.{name}.exists",
            exists,
            f"missing archived file: {c.ARCHIVE_DIR}/runs/{key}/{name}",
        )
        if not exists:
            raise FileNotFoundError(f"missing archived file: {name}")
        record_now = file_record(path)
        spec = raw_spec.get(name, {})
        log.add(
            f"files.{name}.matches_manifest",
            record_now["bytes"] == spec.get("bytes")
            and record_now["sha256"] == spec.get("sha256")
            and spec.get("path") == f"{c.ARCHIVE_DIR}/runs/{key}/{name}",
            f"{name}: archived bytes do not match the manifest",
        )

    records_spec = entry.get("records", {})
    record_rel = f"{c.ARCHIVE_DIR}/runs/{key}/record.json"
    record_path = run_dir / "record.json"
    log.add(
        "record.file_exists",
        record_path.is_file(),
        f"missing {record_rel}",
    )
    if not record_path.is_file():
        raise FileNotFoundError("missing normalized record.json")
    record_now = file_record(record_path)
    record_spec = records_spec.get("record", {})
    log.add(
        "record.file_matches_manifest",
        record_spec.get("path") == record_rel
        and record_spec.get("bytes") == record_now["bytes"]
        and record_spec.get("sha256") == record_now["sha256"],
        "record.json bytes do not match the manifest",
    )

    record = load_json(record_path)
    report = load_json(run_dir / "report.json")
    summary = load_json(run_dir / "summary.json")
    stdout_text = (run_dir / "stdout.log").read_text(encoding="utf-8")
    stderr_text = (run_dir / "stderr.log").read_text(encoding="utf-8")

    # ---------- config content ------------------------------------------
    log.add(
        "config.report_equals_official_toml",
        report.get("config") == cfg,
        "report.config differs from the frozen configs/*.toml",
    )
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
    log.add(
        "config.protocol_fields",
        protocol_fields,
        "n_epochs/seed/batch/patience/amp/optimizer/data fields changed",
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
    log.add(
        "config.method_fields",
        model_fields,
        "model architecture fields do not match the frozen method configuration",
    )

    # ---------- normalized wrapper record -------------------------------
    log.add(
        "record.identity_and_order",
        record.get("run_key") == key
        and record.get("method") == method
        and record.get("seed") == seed
        and record.get("run_index") == index
        and record.get("order") == list(c.RUN_KEYS),
        "record identity, index or order is inconsistent",
    )
    log.add(
        "record.exit_code_zero",
        record.get("exit_code") == 0 and entry.get("exit_code") == 0,
        f"record exit_code={record.get('exit_code')} manifest exit_code={entry.get('exit_code')}",
    )
    log.add(
        "record.env_overrides",
        record.get("env_overrides") == {"PYTHONUTF8": "1"},
        "expected exactly PYTHONUTF8=1 as the environment override",
    )
    expected_config_site = (
        f"{c.SITE_UPSTREAM_PAPER}/exp/{method}/why/classif-num-medium-0-wine/"
        f"0-evaluation/{seed}.toml"
    )
    expected_output_rel = f"exp/{c.EXPERIMENT_NAME}/{method}/seed-{seed}-evaluation/0"
    expected_command = [
        ".venv/Scripts/python.exe",
        "bin/model.py",
        expected_config_site,
        "--output",
        expected_output_rel,
    ]
    log.add(
        "record.paths_and_command",
        record.get("cwd") == c.SITE_UPSTREAM_PAPER
        and record.get("python_executable") == ".venv/Scripts/python.exe"
        and record.get("output_rel_path") == expected_output_rel
        and record.get("output_path") == c.site_output_path(method, seed)
        and record.get("command") == expected_command
        and record.get("command_line") == subprocess.list2cmdline(expected_command),
        "record cwd, interpreter, output path or command is inconsistent",
    )
    record_config = record.get("config", {})
    log.add(
        "record.config_reference",
        record_config.get("official_path") == expected_config_site
        and record_config.get("official_sha256") == expected_config
        and record_config.get("snapshot_path") == f"configs/{key}.toml"
        and record_config.get("snapshot_sha256") == expected_config
        and record_config.get("expected_sha256") == expected_config
        and record_config.get("snapshot_byte_identical") is True,
        "record config hashes or snapshot pointer are inconsistent",
    )
    dataset_hashes = {name: spec["sha256"] for name, spec in c.DATASET_FILES.items()}
    preflight_sha = manifest.get("frozen", {}).get("preflight", {}).get("sha256")
    log.add(
        "record.frozen_hashes",
        record.get("model_py_sha256") == c.EXPECTED_MODEL_SHA256
        and record.get("data_sha256") == dataset_hashes
        and record.get("cache_sha256") == {c.CACHE_NAME: c.CACHE_SHA256}
        and record.get("env_lock_sha256") == c.LOCK_SHA256_LF
        and record.get("preflight_json_sha256") == preflight_sha,
        "record model/data/cache/lock/preflight hashes do not match the frozen values",
    )
    if method == "tabm":
        head_dirs = [
            c.site_output_path("tabm", seed).replace(
                f"seed-{seed}-evaluation", f"seed-{seed}-{tag}-evaluation"
            )
            for tag in ("best-head", "greedy-heads")
        ]
    else:
        head_dirs = []
    log.add(
        "record.head_selection_dirs",
        record.get("expected_official_head_selection_dirs") == head_dirs,
        "expected official head-selection sibling directories are inconsistent",
    )
    log.add(
        "record.log_paths",
        record.get("stdout_path") == f"{c.ARCHIVE_DIR}/runs/{key}/stdout.log"
        and record.get("stderr_path") == f"{c.ARCHIVE_DIR}/runs/{key}/stderr.log",
        "record stdout/stderr pointers do not match the archive paths",
    )
    post = record.get("post_exit_observation", {})
    log.add(
        "record.post_exit_observation",
        post.get("DONE_exists") is True
        and post.get("report_json_exists") is True
        and post.get("stdout_bytes") == raw_spec.get("stdout.log", {}).get("bytes")
        and post.get("stderr_bytes") == raw_spec.get("stderr.log", {}).get("bytes")
        and post.get("stdout_sha256") == raw_spec.get("stdout.log", {}).get("sha256")
        and post.get("stderr_sha256") == raw_spec.get("stderr.log", {}).get("sha256"),
        "post-exit log sizes or hashes do not match the archived logs",
    )

    # ---------- timing ---------------------------------------------------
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
    timing = entry.get("timing", {})
    common_fields = (
        "wall_clock_seconds",
        "wall_clock_perf_start",
        "wall_clock_perf_end",
        "wall_start",
        "wall_end",
        "timer",
    )
    log.add(
        "timing.manifest_matches_record",
        all(timing.get(field) == record.get(field) for field in common_fields)
        and record.get("timer") == c.WALL_TIMER_DESCRIPTION
        and timing.get("timer") == c.WALL_TIMER_DESCRIPTION,
        "manifest timing fields differ from the archived record",
    )
    log.add(
        "timing.summary_time_equals_report",
        summary.get("time") == report.get("time"),
        "summary.time differs from report.time",
    )
    try:
        official_seconds = parse_timer(report.get("time", ""))
        official_ok = (
            timing.get("official_timer") == report.get("time")
            and is_finite_number(timing.get("official_timer_seconds"))
            and abs(timing["official_timer_seconds"] - official_seconds) < 1e-9
        )
    except (ValueError, TypeError):
        official_seconds = float("nan")
        official_ok = False
    log.add(
        "timing.official_timer_matches_manifest",
        official_ok and official_seconds > 0,
        "official timer string or parsed seconds are inconsistent",
    )
    log.add(
        "timing.official_timer_below_wall_clock",
        is_finite_number(wall) and official_seconds < wall,
        f"official_timer={official_seconds}s wall_clock={wall}s",
    )

    # ---------- report, summary and metrics -----------------------------
    log.add(
        "report.function_and_prediction_type",
        report.get("function") == c.OFFICIAL_FUNCTION and report.get("prediction_type") == "probs",
        "report.function or prediction_type is not the official entry value",
    )
    log.add(
        "report.gpus",
        report.get("gpus") == [c.RECORDED_GPU]
        and summary.get("gpus") == report.get("gpus")
        and manifest.get("frozen", {}).get("runtime", {}).get("device_names") == [c.RECORDED_GPU],
        f"gpus={report.get('gpus')}",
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
        and summary.get("n_parameters") == n_parameters
        and entry.get("summary", {}).get("n_parameters") == n_parameters,
        f"n_parameters={n_parameters}",
    )
    scores = {split: report["metrics"][split]["score"] for split in c.SPLIT_SIZES}
    log.add(
        "summary.scores_equal_report",
        summary.get("scores") == scores and summary.get("function") == report.get("function"),
        "summary scores/function differ from the report",
    )
    log.add(
        "manifest.summary_matches_report",
        entry.get("summary", {}).get("scores") == scores
        and entry.get("summary", {}).get("gpus") == report.get("gpus")
        and entry.get("summary", {}).get("time") == report.get("time"),
        "manifest summary differs from the report",
    )
    metric_keys = ("score", "accuracy", "cross-entropy", "roc-auc")
    for split, size in c.SPLIT_SIZES.items():
        metrics = report.get("metrics", {}).get(split, {})
        finite = all(is_finite_number(metrics.get(key)) for key in metric_keys)
        support = metrics.get("weighted avg", {}).get("support")
        log.add(
            f"metrics.{split}",
            finite and support == float(size) and metrics.get("accuracy") == metrics.get("score"),
            f"split={split} finite={finite} support={support}",
        )

    # ---------- training facts recorded by the site verification --------
    training = entry.get("training", {})
    best_step = report.get("best_step")
    epoch_size = report.get("epoch_size")
    try:
        best_epoch = best_step // epoch_size
        epochs_run = training.get("epochs_run")
        patience = cfg.get("patience")
        training_ok = (
            isinstance(best_step, int)
            and not isinstance(best_step, bool)
            and best_step > 0
            and best_step % epoch_size == 0
            and training.get("epoch_size") == epoch_size
            and training.get("best_step") == best_step
            and training.get("best_epoch") == best_epoch
            and isinstance(epochs_run, int)
            and epochs_run > 0
            and training.get("final_step") == epoch_size * epochs_run
            and 1 <= best_epoch <= epochs_run
            and training.get("early_stopping_patience") == patience
            and training.get("early_stopping_bad_updates") == patience
            and best_epoch + patience == epochs_run
        )
    except (TypeError, ZeroDivisionError):
        training_ok = False
    log.add(
        "training.manifest_internally_consistent",
        training_ok,
        "best_step/epoch/patience fields are inconsistent with the recorded training",
    )
    site = entry.get("site", {})
    log.add(
        "site.verification_status",
        site.get("status") == "valid"
        and site.get("checks_total") == EXPECTED_SITE_CHECKS
        and site.get("checks_failed") == [],
        f"site status={site.get('status')} checks={site.get('checks_total')}",
    )

    # ---------- raw logs -------------------------------------------------
    win_rel = f"exp\\{c.EXPERIMENT_NAME}\\{method}\\seed-{seed}-evaluation\\0"
    log.add(
        "log.official_banners",
        f"[>>>] {win_rel} |" in stdout_text and f"[<<<] {win_rel} |" in stdout_text,
        "official start/finish banners are missing from stdout.log",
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
        "a Python traceback appears in the archived logs",
    )

    # ---------- predictions, np.round recomputation, optional labels -----
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as prediction_file:
        log.add(
            "predictions.keys",
            set(prediction_file.files) == set(c.SPLIT_SIZES),
            f"prediction keys: {sorted(prediction_file.files)}",
        )
        arrays = {split: prediction_file[split] for split in c.SPLIT_SIZES}
    recorded_accuracy = entry.get("recomputed_accuracy", {})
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
        ties = np.flatnonzero(values == 0.5)
        recorded = recorded_accuracy.get(split, {})
        tie_record = recorded.get("exact_half_ties", {})
        log.add(
            f"predictions.{split}.half_ties_match_manifest",
            tie_record.get("count") == int(ties.size)
            and tie_record.get("indices") == [int(index_) for index_ in ties],
            f"exact 0.5 indices={ties.tolist()} manifest={tie_record.get('indices')}",
        )
        reported = report["metrics"][split]["score"]
        recomputed = recorded.get("recomputed")
        log.add(
            f"metrics.{split}.recorded_recompute_consistent",
            recorded.get("rule") == c.PROBABILITY_RULE
            and recorded.get("reported_score") == reported
            and is_finite_number(recomputed)
            and abs(recomputed - reported) < 1e-12
            and recorded.get("abs_diff") == abs(recomputed - reported),
            "manifest recomputed accuracy record is inconsistent with the report",
        )
        if labels_dir is None:
            continue
        labels_path = Path(labels_dir) / f"Y_{split}.npy"
        truth = np.load(labels_path, allow_pickle=False)
        counts = (int(np.count_nonzero(truth == 0)), int(np.count_nonzero(truth == 1)))
        log.add(
            f"labels.{split}.shape_and_counts",
            truth.shape == (size,)
            and counts == c.SPLIT_CLASS_COUNTS[split]
            and bool(np.isin(truth, [0, 1]).all()),
            f"shape={truth.shape} counts={counts}",
        )
        fresh = recompute_split(truth, values)
        log.add(
            f"labels.{split}.accuracy_equals_report",
            abs(fresh["recomputed"] - reported) < 1e-12
            and report["metrics"][split]["accuracy"] == reported,
            f"np.round accuracy={fresh['recomputed']} report={reported}",
        )
        log.add(
            f"labels.{split}.matches_manifest",
            fresh["recomputed"] == recorded.get("recomputed")
            and fresh["correct_count"] == recorded.get("correct_count")
            and fresh["class_zero_count"] == recorded.get("class_zero_count")
            and fresh["class_one_count"] == recorded.get("class_one_count")
            and fresh["exact_half_ties"] == tie_record,
            "fresh recomputation differs from the archived accuracy record",
        )


def verify_archive(
    root: Path | str = c.REPO_ROOT,
    labels_dir: Path | str | None = None,
    run_keys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Verify archived runs without modifying them and return a JSON-ready report."""

    repo = Path(root).resolve()
    labels = Path(labels_dir).resolve() if labels_dir is not None else None
    manifest_path = repo / c.ARCHIVE_MANIFEST
    base: dict[str, Any] = {
        "tool": "dataforge verify",
        "verification_version": 1,
        "mode": "archive+labels" if labels is not None else "archive-only",
        "manifest": {"path": c.ARCHIVE_MANIFEST},
    }
    if not manifest_path.is_file():
        return {
            **base,
            "all_valid": False,
            "all_six_valid": False,
            "runs_checked": 0,
            "valid_runs": 0,
            "error": f"manifest not found: {c.ARCHIVE_MANIFEST}",
            "runs": [],
        }
    manifest_sha = sha256_file(manifest_path)
    manifest = load_json(manifest_path)
    base["manifest"]["sha256"] = manifest_sha
    if run_keys is None:
        selected = list(c.RUN_KEYS)
    else:
        unknown = [key for key in run_keys if key not in c.RUN_KEYS]
        if unknown:
            raise ValueError(f"unknown run keys: {unknown}")
        selected = [key for key in c.RUN_KEYS if key in set(run_keys)]

    global_log = CheckLog()
    _check_global(repo, manifest, global_log)
    entries = {entry.get("key"): entry for entry in manifest.get("runs", [])}
    results: list[dict[str, Any]] = []
    for index, key in enumerate(c.RUN_KEYS):
        if key not in selected:
            continue
        entry = entries.get(key)
        log = CheckLog()
        method = key.split("-seed-")[0]
        seed = int(key.rsplit("-", 1)[1])
        if entry is None:
            log.add("manifest.entry_present", False, f"missing manifest entry for {key}")
        else:
            try:
                _verify_run(repo, manifest, entry, index, log, labels)
            except Exception as error:  # noqa: BLE001 - reported as a failed check
                log.add(
                    "run.exception",
                    False,
                    f"{type(error).__name__}: {error}",
                )
        status = "valid" if global_log.all_passed and log.all_passed else "invalid"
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
                "checks": log.checks,
            }
        )
    valid = sum(1 for result in results if result["status"] == "valid")
    report: dict[str, Any] = {
        **base,
        "archive_checks_total": global_log.total,
        "archive_checks_passed": global_log.total - len(global_log.failed_names),
        "archive_checks_failed": global_log.failed_names,
        "archive_failures": global_log.failures,
        "runs_checked": len(results),
        "valid_runs": valid,
        "all_valid": global_log.all_passed and valid == len(results),
        "all_six_valid": global_log.all_passed
        and len(results) == len(c.RUN_KEYS)
        and valid == len(c.RUN_KEYS),
        "runs": results,
    }
    return report
